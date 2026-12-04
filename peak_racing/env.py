import base64
from collections import deque
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .prepare import DEFAULT_PROJECT, godot_binary, read_simulation
from .scenarios import CONTRACT, IMAGE_SHAPE, VISION, Sampler, dimension, draw_scenario


class WorldProcess:
    def __init__(self, project=DEFAULT_PROJECT, vision=False):
        read_simulation(project)
        game = Path(project).resolve() / "game"
        if not (game / "training/TrainingEntry.tscn").exists():
            raise FileNotFoundError(f"Missing training scene under {game}. Run prepare first.")
        self.process = self.peer = self.stream = None
        self.log = tempfile.TemporaryFile(mode="w+b")
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listener.settimeout(0.25)
                display = ["--disable-render-loop", "--rendering-method", "gl_compatibility", "--resolution", "160x90", "--position", "-16000,-16000"] if vision else ["--headless"]
                flags = {}
                if os.name == "nt":
                    flags["creationflags"] = subprocess.CREATE_NO_WINDOW
                self.process = subprocess.Popen([
                    godot_binary(), *display, "--audio-driver", "Dummy", "--fixed-fps", "120",
                    "--path", str(game), "res://training/TrainingEntry.tscn", "--",
                    str(listener.getsockname()[1]), *(["vision"] if vision else [])], stdout=self.log, stderr=subprocess.STDOUT, **flags)
                deadline = time.monotonic() + 60
                while self.process.poll() is None and time.monotonic() < deadline:
                    try:
                        self.peer, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
            if self.peer is None:
                raise RuntimeError("Godot did not connect. " + self.log_tail())
            self.peer.settimeout(90)
            self.peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.stream = self.peer.makefile("rwb")
            ready = self.receive()
            self.timed_trials = ready.get("timed_trials", False)
            if vision and not ready.get("vision"):
                raise ValueError("Prepare the vision-capable training world first")
            if (ready.get("physics_hz"), ready.get("repeat")) != (CONTRACT["physics_hz"], CONTRACT["action_repeat"]):
                raise RuntimeError(f"Unexpected Godot training clock {ready}")
        except BaseException:
            self.close()
            raise

    def log_tail(self):
        self.log.seek(0, 2)
        self.log.seek(max(self.log.tell() - 4500, 0))
        return self.log.read().decode(errors="replace")

    def _stream(self):
        if self.stream is None:
            raise RuntimeError("Godot connection is closed")
        return self.stream

    def receive(self):
        line = self._stream().readline(2**20)
        if not line.endswith(b"\n"):
            raise RuntimeError("Godot closed the connection or exceeded the message size. " + self.log_tail())
        packet = json.loads(line)
        if "error" in packet:
            raise RuntimeError("Godot: " + packet["error"])
        return packet

    def request(self, op, **values):
        stream = self._stream()
        stream.write(json.dumps(dict(op=op, **values), allow_nan=False).encode() + b"\n")
        stream.flush()
        return self.receive()

    def close(self):
        if self.stream is not None:
            self.stream.close()
        if self.peer is not None:
            self.peer.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


class RacingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg, project, control="policy", sampler: Sampler | None = None):
        self.cfg, self.project, self.control, self.sampler = cfg, project, control, sampler
        self.observation_space = spaces.Box(-CONTRACT["clip"], CONTRACT["clip"],
                                            (dimension(control == "residual"),), dtype=np.float32)
        self.vision = cfg.get("observation", "state") == "vision"
        if self.vision:
            if control == "residual":
                raise ValueError("Residual policies require state observations")
            self.observation_space = spaces.Box(0, 255, IMAGE_SHAPE, dtype=np.uint8)
        self.history = {}
        self.keyboard = cfg["input_mode"] == "keyboard"
        self.action_space = spaces.MultiDiscrete([3, 3]) if self.keyboard else spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.neutral_action = np.ones(2, np.int64) if self.keyboard else np.zeros(2, np.float32)
        self.world = None
        self.done = True
        self.pool = []
        self.weak = []
        self.sessions = {}

    def set_pool(self, paths, weak):
        self.pool, self.weak = paths, weak

    def set_pace_ready(self, ready, weak_corners=None, fast_track=None):
        if self.sampler is not None:
            self.sampler.set_pace_ready(ready, weak_corners, fast_track)

    def sampler_state(self):
        if self.sampler is None:
            raise RuntimeError("This environment has no scenario sampler")
        return self.sampler.state()

    def _observations(self, packet):
        if self.vision:
            self.frames = {}
            for key, encoded in packet["images"].items():
                i = int(key)
                pixels = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8)
                frame = pixels.reshape(VISION["height"], VISION["width"], 3).transpose(2, 0, 1)
                history = self.history.setdefault(i, deque(maxlen=VISION["history"]))
                history.append(frame)
                while len(history) < history.maxlen:
                    history.append(frame)
                self.frames[i] = np.concatenate(history)
            return self.frames[0]
        self.frames = {int(i): np.asarray(obs, dtype=np.float32) for i, obs in packet["observations"].items()}
        for i, obs in self.frames.items():
            residual = self.scenario["grid"][i]["control"] == "residual"
            if obs.shape != (dimension(residual),) or not np.isfinite(obs).all() or np.abs(obs).max() > CONTRACT["clip"]:
                raise ValueError(f"Invalid observation for vehicle {i}")
        return self.frames[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario" in options:
            self.scenario = options["scenario"]
        elif self.sampler:
            self.scenario = self.sampler.sample(self.control)
        else:
            self.scenario = draw_scenario(self.cfg, "solo", int(self.np_random.integers(2**31)), "train", self.control)
        if self.scenario["input_mode"] != self.cfg["input_mode"]:
            raise ValueError("Scenario uses another input device")
        if self.scenario["grid"][0]["control"] != self.control:
            raise ValueError("Observation/action mode differs from the scenario")
        self.history.clear()
        self.frozen = {}
        if self.pool:
            from .models import FrozenActor
            rng = np.random.default_rng(self.scenario["seed"])
            for i, entry in enumerate(self.scenario["grid"][1:], 1):
                draw = rng.random()
                if entry["control"] == "parked" or draw < 0.4:
                    continue
                path = str(rng.choice(self.weak if draw >= 0.8 and self.weak else self.pool))
                if path not in self.sessions:
                    self.sessions[path] = FrozenActor(Path(path))
                if self.sessions[path].vision != self.vision:
                    raise ValueError("Opponent uses another observation type")
                if self.sessions[path].input_mode != self.cfg["input_mode"]:
                    raise ValueError("Opponent uses another input device")
                self.frozen[i] = self.sessions[path]
                entry["control"] = self.frozen[i].control
        if self.world is None:
            self.world = WorldProcess(self.project, self.vision)
        if self.scenario["start"] == "rolling" and not self.world.timed_trials:
            raise ValueError("Prepare the current training world for rolling time trials")
        packet = self.world.request("reset", scenario=self.scenario)
        self.done = False
        return self._observations(packet), packet["info"]

    def step(self, action):
        if self.done or self.world is None:
            raise RuntimeError("reset() is required before step()")
        action = np.asarray(action) if self.keyboard else np.asarray(action, dtype=np.float32)
        if (self.keyboard and not np.issubdtype(action.dtype, np.integer)) or not self.action_space.contains(action):
            raise ValueError(f"Invalid policy action {action}")
        actions = {0: (action - 1 if self.keyboard else action).tolist()}
        for actor in set(self.frozen.values()):
            indices = [i for i, frozen in self.frozen.items() if frozen is actor]
            for i, predicted in zip(indices, actor(np.stack([self.frames[i] for i in indices])), strict=True):
                actions[i] = (predicted - 1 if self.keyboard else predicted).tolist()
        packet = self.world.request("step", actions=actions)
        obs = self._observations(packet)
        info = packet["info"]
        reward = float(packet["reward"])
        terminated = packet["terminated"]
        if not math.isfinite(reward) or not 1 <= info["physics_steps"] <= CONTRACT["action_repeat"]:
            raise ValueError("Invalid physical transition")
        boundary = self.sampler.advance() if self.sampler else False
        truncated = boundary and not terminated
        self.done = terminated or truncated
        if truncated:
            info["end_reason"] = "curriculum"
        if self.done and self.frozen:
            info["opponents"] = [a.path for a in self.frozen.values()]
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.world is not None:
            self.world.close()
            self.world = None

