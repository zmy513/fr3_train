"""Offline DP inference and checkpoint parity on raw or pre-cropped frames."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import yaml

from dp_baseline.config import ACT_ROOT, CAMERAS
from dp_baseline.guard import require_act_gpu_release
from dp_baseline.model import ActionPolicy, FullPolicy
from dp_baseline.visual_encoder import VisualEncoder


def observations(path, cropped=False):
    with np.load(path, allow_pickle=False) as raw:
        frames = [torch.from_numpy(raw[camera]) for camera in CAMERAS]
        state = torch.from_numpy(raw["state"]).float()
    if state.ndim == 2:
        state = state.unsqueeze(0)
        frames = [item.unsqueeze(0) for item in frames]
    if state.ndim != 3 or state.shape[1:] != (2, 15) or any(item.shape[:2] != state.shape[:2] for item in frames):
        raise ValueError("Expected matching two-frame camera observations and state (..., 2, 15)")
    shape = (3, 320, 580) if cropped else (480, 640, 3)
    if any(item.ndim != 5 or item.shape[-3:] != shape or item.dtype != torch.uint8 for item in frames):
        raise ValueError(f"Expected uint8 image history ending in {shape}")
    return torch.stack(frames, dim=2), state


def init_noise(cfg, batch, device, seed=42):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn((batch, cfg["horizon"], cfg["action_dim"]), generator=generator, device=device)


def autocast(device, precision):
    return torch.autocast(device.type, dtype=torch.float16, enabled=precision == "fp16")


def _load(model, path, device):
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
    return model.to(device).eval()


class OfflinePolicy:
    def __init__(self, bundle, mode="full", device="cuda", precision="fp16"):
        self.path = Path(bundle).resolve()
        self.device = torch.device(device)
        self.precision = precision
        if self.device.type == "cuda" and (ACT_ROOT / "scripts/train.py").is_file():
            require_act_gpu_release()
        elif self.device.type == "cpu" and precision != "fp32":
            raise ValueError("Use FP32 for CPU inference")
        self.cfg = yaml.safe_load((self.path / "config.yaml").read_text())
        stats = json.loads((self.path / "normalization_stats.json").read_text())
        self.full = None
        if mode == "full":
            self.full = _load(FullPolicy(self.cfg, stats), self.path / "full_policy.pt", self.device)
            self.visual, self.action = self.full.visual, self.full.action
        else:
            self.visual = _load(VisualEncoder(self.cfg), self.path / "visual_encoder.pt", self.device)
            self.action = _load(ActionPolicy(self.cfg, stats), self.path / "action_policy.pt", self.device)

    def features(self, images, cropped):
        b, t = images.shape[:2]
        return self.visual(*images.flatten(0, 1).unbind(dim=1), cropped=cropped).unflatten(0, (b, t))

    @torch.inference_mode()
    def predict(self, images, state, *, cropped=False, noise=None):
        images = images.to(self.device)
        state = state.to(self.device, dtype=torch.float32)
        noise = noise.to(self.device, dtype=torch.float32) if noise is not None else None
        with autocast(self.device, self.precision):
            if self.full is not None:
                return self.full.predict(images, state, noise, cropped)
            visual = self.features(images, cropped)
            return self.action(visual, state, noise=noise)

    def benchmark(self, images, state, cropped, iterations):
        return timings(self.visual, self.action, images.to(self.device), state.to(self.device), cropped, iterations,
                       self.device, self.precision)


class ActionQueue:
    """Accept each adjacent observation and compute only the history needed at replanning."""

    def __init__(self, policy, execution_steps=5):
        self.policy = policy
        self.reset()
        self.set_steps(execution_steps)

    def set_steps(self, steps):
        if steps not in (1, 3, 5, 10):
            raise ValueError("Execution length must be 1, 3, 5 or 10")
        self.steps = steps
        self.actions.clear()

    def reset(self):
        self.history = deque(maxlen=2)
        self.actions = deque()

    @torch.inference_mode()
    def next_action(self, images, state, cropped=False):
        # A frame is stored as provided and only encoded when needed for a replan.
        self.history.append({"images": images, "state": state, "cropped": cropped, "encoded": None})
        if not self.actions:
            device = self.policy.device
            history = [self.history[0], self.history[-1]]
            with autocast(device, self.policy.precision):
                for frame in history:
                    if frame["encoded"] is None:
                        views = tuple(view.to(device, non_blocking=True) for view in frame["images"])
                        frame["encoded"] = self.policy.visual(*views, cropped=frame["cropped"])
                features = torch.stack([frame["encoded"] for frame in history], dim=1)
                states = torch.stack([frame["state"].to(device).float() for frame in history], dim=1)
                chunk = self.policy.action(features, states)
            self.actions.extend(chunk[:, 1:1 + self.steps].unbind(1))
        return self.actions.popleft()


@torch.inference_mode()
def timings(visual, action, images, state, cropped, iterations, device, precision):
    if iterations < 1:
        raise ValueError("At least one benchmark iteration is required")
    noise = init_noise(action.cfg, len(state), device)
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    image_samples, action_samples = [], []
    for i in range(iterations + 3):
        synchronize()
        start = time.perf_counter()
        with autocast(device, precision):
            b, t = images.shape[:2]
            features = visual(*images.flatten(0, 1).unbind(1), cropped=cropped).unflatten(0, (b, t))
            synchronize()
            middle = time.perf_counter()
            action(features, state, noise=noise)
        synchronize()
        end = time.perf_counter()
        if i >= 3:
            image_samples.append((middle - start) * 1000)
            action_samples.append((end - middle) * 1000)
    def describe(values):
        return {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
    return {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU", "precision": precision,
        "vision_ms": describe(image_samples), "denoise_ms": describe(action_samples),
        "end_to_end_ms": describe(np.array(image_samples) + np.array(action_samples)),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "iterations": iterations,
    }


@torch.inference_mode()
def compare_models(model, images, state, cropped, iterations):
    model.eval()
    device = next(model.parameters()).device
    images, state = images.to(device), state.to(device)
    cfg = model.action.cfg
    stats = {
        key: {bound: getattr(model.action, f"{label}_{bound}").cpu().tolist() for bound in ("min", "max")}
        for label, key in (("state", "observation.state"), ("action", "action"))
    }
    split_visual = VisualEncoder(cfg).eval()
    split_action = ActionPolicy(cfg, stats).eval()
    split_visual.load_state_dict(model.visual.state_dict())
    split_action.load_state_dict(model.action.state_dict())
    split_visual, split_action = split_visual.to(device), split_action.to(device)
    noise = init_noise(cfg, len(state), device)
    with autocast(device, "fp16"):
        full = model.predict(images, state, noise, cropped)
        b, t = images.shape[:2]
        features = split_visual(*images.flatten(0, 1).unbind(1), cropped=cropped).unflatten(0, (b, t))
        split = split_action(features, state, noise=noise)
    torch.testing.assert_close(full, split, rtol=0, atol=0)
    difference, shape = (full - split).abs().max().item(), list(full.shape)
    model.cpu()
    del full, split, features
    torch.cuda.empty_cache()
    result = timings(split_visual, split_action, images, state, cropped, iterations, device, "fp16")
    return dict(result, max_split_difference=difference, shape=shape, resident_models=1)


class VisualExport(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, top, side, wrist_left, wrist_right):
        return self.visual(top, side, wrist_left, wrist_right, cropped=False)


class DenoiseExport(nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = action

    def forward(self, features, state, noisy_action, timestep):
        return self.action.denoise(features, state, noisy_action, timestep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("full", "split"), default="full")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cropped", action="store_true")
    parser.add_argument("--benchmark", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    policy = OfflinePolicy(args.bundle, args.mode, args.device, args.precision)
    images, state = observations(args.observation, args.cropped)
    if args.benchmark is not None:
        print(json.dumps(policy.benchmark(images, state, args.cropped, args.benchmark), indent=2))
    else:
        noise = init_noise(policy.cfg, len(state), policy.device, args.seed)
        action = policy.predict(images, state, cropped=args.cropped, noise=noise).cpu().numpy()
        if args.output:
            with args.output.open("xb") as output:
                np.save(output, action)
        else:
            print(json.dumps(action.tolist()))


if __name__ == "__main__":
    main()
