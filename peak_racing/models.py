import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO

from .prepare import REVISION, SIM
from .scenarios import CONTRACT, dimension


def training_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Check the NVIDIA driver and the CUDA build of PyTorch.")
    return requested


def policy_kwargs():
    return dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.Tanh, log_std_init=-0.7)


def new_ppo(env, cfg, seed, device, method):
    model = PPO("MlpPolicy", env, seed=seed, device=device, n_steps=cfg["rollout"] // cfg["envs"],
                learning_rate=cfg["lr_start"], policy_kwargs=policy_kwargs(), **cfg["ppo"])
    if method == "m3_residual_ppo":
        layer = model.policy.action_net
        if not isinstance(layer, nn.Linear) or layer.bias is None:
            raise TypeError("M3 residual action head must be a linear layer with bias")
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    return model


def copy_actor(source, dest):
    dest.mlp_extractor.policy_net.load_state_dict(source.mlp_extractor.policy_net.state_dict())
    dest.action_net.load_state_dict(source.action_net.state_dict())


class Actor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.hidden = policy.mlp_extractor.policy_net
        self.output = policy.action_net

    def forward(self, observation):
        return self.output(self.hidden(observation)).clamp(-1., 1.)


class FrozenActor:
    def __init__(self, path):
        import onnxruntime as ort
        self.path = str(Path(path).resolve())
        metadata = json.loads((path / "model.json").read_text())
        if metadata.get("game_revision") != REVISION:
            raise ValueError(f"Model {path} belongs to a different Peak Racing release")
        self.control = metadata["control"]
        if json.loads((path / "observation.json").read_text()) != CONTRACT:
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
        return out


def export_actor(policy, method, destination, capability=None):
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
        size = dimension(residual)
        examples = np.random.default_rng(726).uniform(-2, 2, (8, size)).astype(np.float32)
        x = torch.from_numpy(examples)
        with torch.no_grad():
            torch.onnx.export(actor, (x[:2],), str(package / "policy.onnx"), input_names=["observation"],
                              output_names=["action"], dynamic_shapes=({0: torch.export.Dim("batch")},),
                              opset_version=18, dynamo=True, external_data=False, verbose=False)
            reference = actor(x).numpy()
        metadata = dict(game_revision=REVISION, method=method, control="residual" if residual else "policy", input_dim=size, action_dim=2,
                        decision_hz=CONTRACT["physics_hz"] / CONTRACT["action_repeat"],
                        residual_scale=CONTRACT["residual_scale"] if residual else None,
                        base_driver="Peak Racing ComputerDriver / normal / forward only" if residual else None)
        (package / "model.json").write_text(json.dumps(metadata, indent=2))
        (package / "capability.json").write_text(json.dumps(capability or {}, indent=2))
        shutil.copy2(SIM / "observation.json", package)
        np.savez(package / "reference.npz", observation=examples, action=reference)
        verify_export(package)
        package.rename(destination)


def verify_export(path):
    path = Path(path)
    actor = FrozenActor(path)
    with np.load(path / "reference.npz", allow_pickle=False) as oracle:
        for count in (1, 8):
            np.testing.assert_allclose(actor(oracle["observation"][:count]), oracle["action"][:count],
                                       atol=1e-5, rtol=1e-5)

