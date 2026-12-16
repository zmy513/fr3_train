"""Offline observation-to-action inference on a single GPU."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fr3_act.config import CAMERAS, read_yaml
from fr3_act.engine import autocast
from models.act_policy import ActionPolicy
from models.full_policy import FullACTPolicy, LowDimNormalization
from models.visual_encoder import VisualEncoder


def load_observation(path):
    with np.load(path, allow_pickle=False) as arrays:
        images = tuple(torch.from_numpy(arrays[key]) for key in CAMERAS)
        state = torch.from_numpy(arrays["state"])
    images = tuple(image.unsqueeze(0) if image.ndim == 3 else image for image in images)
    state = state.unsqueeze(0) if state.ndim == 1 else state
    return images, state.float()


class OfflinePolicy:
    def __init__(self, checkpoint, *, split=False, precision="fp16", execute=5):
        root = Path(checkpoint)
        self.cfg = read_yaml(root / "config.yaml")
        self.cfg["image_preprocessing"] = read_yaml(root / "image_preprocessing.yaml")
        self.precision = precision
        self.queue = deque()
        self.set_execution_steps(execute)
        self.split = split
        if split:
            self.visual = self._load(VisualEncoder(self.cfg), root / "visual_encoder.pt")
            self.action = self._load(ActionPolicy(self.cfg), root / "action_policy.pt")
        else:
            self.full = self._load(FullACTPolicy(self.cfg), root / "full_policy.pt")
            self.visual, self.action = self.full.visual, self.full.action
        stats = json.loads((root / "normalization_stats.json").read_text())
        self.norm = LowDimNormalization(self.action.cfg, stats, "cuda")

    @staticmethod
    def _load(model, path):
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return model.eval().cuda()

    def set_execution_steps(self, steps):
        if steps not in (1, 3, 5, 10):
            raise ValueError("Supported action consumption lengths are 1, 3, 5 and 10")
        self.execute = steps
        self.reset()

    def reset(self):
        self.queue.clear()

    @torch.inference_mode()
    def predict(self, images, state, *, cropped=False):
        inputs = tuple(image.to("cuda", non_blocking=True) for image in images)
        state = self.norm.state(state.to("cuda", non_blocking=True).float())
        if state.ndim != 2 or state.shape[-1] != self.cfg["state_dim"]:
            raise ValueError("Expected robot state (B, 15)")
        if any(len(image) != len(state) for image in inputs):
            raise ValueError("Each camera and the robot state must use the same batch size")
        with autocast(self.precision):
            if self.split:
                features = self.visual(*inputs, cropped=cropped)
                actions = self.action(features, state)
            else:
                actions = self.full(inputs, state, cropped=cropped)
        return self.norm.decode(actions.float())

    @torch.inference_mode()
    def next_action(self, images, state, *, cropped=False):
        if not self.queue:
            chunk = self.predict(images, state, cropped=cropped)
            self.queue.extend(chunk[:, :self.execute].unbind(1))
        return self.queue.popleft()


class VisualExport(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.visual = policy.visual

    def forward(self, top, side, wrist_left, wrist_right):
        return self.visual(top, side, wrist_left, wrist_right)


class ActionExport(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.action = policy.action
        state = policy.norm.norm._tensor_stats["observation.state"]
        action = policy.norm.unnorm._tensor_stats["action"]
        self.register_buffer("state_mean", state["mean"])
        self.register_buffer("state_std", state["std"] + policy.norm.norm.eps)
        self.register_buffer("action_mean", action["mean"])
        self.register_buffer("action_std", action["std"])

    def forward(self, features, state):
        normalized = (state - self.state_mean) / self.state_std
        actions = self.action(features, normalized)
        return actions.float() * self.action_std + self.action_mean
