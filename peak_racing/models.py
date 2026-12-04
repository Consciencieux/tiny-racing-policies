import json
import math
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3 import PPO

from .prepare import REVISION, SIM
from .scenarios import CONTRACT, VISION, IMAGE_SHAPE, dimension


class TrainedPPO(PPO):
    """PPO plus the run state stored in each checkpoint."""

    epoch: int
    bad_epochs: int
    best_score: list | None
    selected_at: int
    saved_rng: bytes
    time_trial_at: int
    best_time_trial_score: list
    corner_history: dict
    corner_probe_index: int
    weak_corners: list
    pace_ready: bool
    last_full_update: int
    best_quick_score: list
    quick_checks: int
    basic_ready: bool
    last_quick_improved: bool
    first_pace_update: int | None
    first_pace_seconds: float | None
    active_seconds: float
    pass_streak: int
    worker_states: list
    pool: list
    anchors: list
    results: dict
    losses: dict

    def train(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        super().train()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.optimizer_seconds = time.perf_counter() - start


def training_device(requested):
    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if requested == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if requested == "cuda" and not cuda:
        raise ValueError("CUDA is unavailable. Check the NVIDIA driver and the CUDA build of PyTorch.")
    if requested == "mps" and not mps:
        raise ValueError("Metal is unavailable. MPS training needs an Apple GPU build of PyTorch.")
    return requested


def policy_kwargs() -> dict[str, object]:
    return dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.Tanh, log_std_init=-0.7)


def new_ppo(env, cfg, seed, device, method):
    vision = cfg.get("observation") == "vision"
    kwargs = policy_kwargs()
    if vision:
        shared = method != "m0_bc" and cfg.get("vision_shared_encoder", False)
        kwargs.update(features_extractor_kwargs=dict(features_dim=128), share_features_extractor=shared)
    model = TrainedPPO("CnnPolicy" if vision else "MlpPolicy", env, seed=seed, device=device, n_steps=cfg["rollout"] // cfg["envs"],
                learning_rate=cfg["lr_start"], policy_kwargs=kwargs, **cfg["ppo"])
    if method == "m3_residual_ppo":
        layer = model.policy.action_net
        if not isinstance(layer, nn.Linear) or layer.bias is None:
            raise TypeError("M3 residual action head must be a linear layer with bias")
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        if isinstance(model.action_space, spaces.MultiDiscrete):
            # Index 1 means "keep expert input" for each residual axis.
            with torch.no_grad():
                layer.bias.view(2, 3)[:, 1] = 0.1
    return model


def copy_actor(source, dest):
    dest.pi_features_extractor.load_state_dict(source.pi_features_extractor.state_dict())
    dest.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    dest.action_net.load_state_dict(source.action_net.state_dict())


class Actor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.keyboard = isinstance(policy.action_space, spaces.MultiDiscrete)
        self.vision = len(policy.observation_space.shape) == 3
        self.features = policy.pi_features_extractor
        self.hidden = policy.mlp_extractor.policy_net
        self.output = policy.action_net

    def forward(self, observation):
        features = self.features(observation / 255.0 if self.vision else observation)
        output = self.output(self.hidden(features))
        if self.keyboard:
            return (output.reshape(-1, 2, 3).argmax(dim=2) - 1).to(output.dtype)
        return output.clamp(-1., 1.)


class FrozenActor:
    def __init__(self, path):
        import onnxruntime as ort
        self.path = str(Path(path).resolve())
        metadata = json.loads((path / "model.json").read_text())
        if metadata.get("game_revision") != REVISION:
            raise ValueError(f"Model {path} belongs to a different Peak Racing release")
        self.control = metadata["control"]
        self.input_mode = metadata.get("input_mode")
        if self.input_mode not in ("keyboard", "gamepad"):
            raise ValueError(f"Model {path} has no player input device")
        self.vision = metadata.get("observation", "state") == "vision"
        if json.loads((path / "observation.json").read_text()) != (VISION if self.vision else CONTRACT):
            raise ValueError(f"Observation contract differs in {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path / "policy.onnx"), options, providers=["CPUExecutionProvider"])

    def __call__(self, observations):
        x = np.asarray(observations, dtype=np.float32)
        raw, = self.session.run(["action"], {"observation": x})
        if not isinstance(raw, np.ndarray):
            raise ValueError(f"Invalid action from {self.path}")
        out = np.asarray(raw, dtype=np.float32)
        if out.shape != (len(x), 2):
            raise ValueError(f"Invalid action from {self.path}")
        low, high = float(out.min()), float(out.max())
        if not math.isfinite(low) or not math.isfinite(high) or max(abs(low), abs(high)) > 1:
            raise ValueError(f"Invalid action from {self.path}")
        if self.input_mode == "keyboard":
            if not np.array_equal(out, np.rint(out)):
                raise ValueError("Keyboard model emitted a fractional key")
            return out.astype(np.int64) + 1
        return out


def model_name(batch_id: str, observation: str, input_mode: str) -> str:
    return f"{batch_id}_{observation}_{input_mode}"


def package_ready(path):
    if not all((path / name).is_file() for name in ("policy.onnx", "model.json", "observation.json")):
        return False
    try:
        if (path / "reference.npz").is_file():
            verify_export(path)
        else:
            FrozenActor(path)
    except Exception:
        # A referenced package may be incomplete or unreadable after a manual copy.
        return False
    return True


def export_actor(policy, method, destination, capability=None, *, batch_id=None):
    from copy import deepcopy
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        package = Path(staging) / "package"
        package.mkdir()
        actor = deepcopy(Actor(policy)).cpu().eval()
        residual = method == "m3_residual_ppo"
        size = math.prod(IMAGE_SHAPE) if actor.vision else dimension(residual)
        rng = np.random.default_rng(726)
        examples = (rng.integers(0, 256, (8, *IMAGE_SHAPE), dtype=np.uint8) if actor.vision
                    else rng.uniform(-2, 2, (8, size))).astype(np.float32)
        x = torch.from_numpy(examples)
        with torch.no_grad():
            torch.onnx.export(actor, (x[:2],), str(package / "policy.onnx"), input_names=["observation"],
                              output_names=["action"], dynamic_shapes=({0: torch.export.Dim("batch")},),
                              opset_version=18, dynamo=True, external_data=False, verbose=False)
            reference = actor(x).numpy()
        observation = "vision" if actor.vision else "state"
        input_mode = "keyboard" if actor.keyboard else "gamepad"
        metadata = dict(observation=observation, game_revision=REVISION, input_mode=input_mode,
                        method=method, control="residual" if residual else "policy", input_dim=size, action_dim=2,
                        decision_hz=CONTRACT["physics_hz"] / CONTRACT["action_repeat"],
                        residual_scale=([1, 1] if actor.keyboard else CONTRACT["residual_scale"]) if residual else None,
                        base_driver="Peak Racing ComputerDriver / normal / forward only" if residual else None)
        if batch_id is not None:
            metadata["batch_id"] = batch_id
            metadata["name"] = model_name(batch_id, observation, input_mode)
        (package / "model.json").write_text(json.dumps(metadata, indent=2))
        (package / "capability.json").write_text(json.dumps(capability or {}, indent=2))
        shutil.copy2(SIM / ("vision.json" if actor.vision else "observation.json"), package / "observation.json")
        np.savez(package / "reference.npz", observation=examples, action=reference)
        verify_export(package)
        package.rename(destination)


def verify_export(path):
    path = Path(path)
    actor = FrozenActor(path)
    with np.load(path / "reference.npz", allow_pickle=False) as oracle:
        for count in (1, 8):
            actions = actor(oracle["observation"][:count])
            if actor.input_mode == "keyboard":
                actions = actions - 1
            np.testing.assert_allclose(actions, oracle["action"][:count],
                                       atol=1e-5, rtol=1e-5)

