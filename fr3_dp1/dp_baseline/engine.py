"""Effective batches, official optimizer updates and fixed DP validation."""
from collections import deque
import os
import random
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dp_baseline.loading import FixedBatchSampler


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def worker_setup(_):
    torch.set_num_threads(1)


def make_loader(windows, cfg, *, consumed=None, limit=None, batches=None, pin_memory=True):
    workers = cfg["loader_workers"]
    if workers:
        os.environ["TMPDIR"] = "/tmp"
        tempfile.tempdir = "/tmp"
    options = {
        "num_workers": workers, "pin_memory": pin_memory, "worker_init_fn": worker_setup,
        "persistent_workers": workers > 0 and consumed is None and limit is None,
        "generator": torch.Generator().manual_seed(cfg["seed"]),
    }
    if workers:
        options.update(multiprocessing_context="spawn", timeout=120, prefetch_factor=2)
    if consumed is None:
        subset = windows if limit is None else Subset(windows, list(range(min(limit, len(windows)))))
        return DataLoader(subset, batch_size=4, **options)
    samples = FixedBatchSampler(len(windows), cfg["micro_batch"], cfg["seed"], consumed, num_batches=batches)
    return DataLoader(windows, batch_sampler=samples, **options)


def finish_training_loader(loader, iterator):
    # Stop submitting new work, then collect already prefetched batches before worker exit.
    loader.batch_sampler.stop()
    for _ in iterator:
        pass


def optimizers(model, cfg):
    preset = model.action.core.config.get_optimizer_preset()
    backbone = [p for name in ("wrist_left", "wrist_right")
                for p in model.visual.encoders[name].backbone.parameters() if p.requires_grad]
    excluded = {id(p) for p in backbone}
    main = [p for p in model.parameters() if p.requires_grad and id(p) not in excluded]
    optimizer = preset.build([
        {"params": main, "name": "action_and_visual_projections"},
        {"params": backbone, "lr": cfg["resnet_lr"], "name": "wrist_backbones"},
    ])
    schedule = model.action.core.config.get_scheduler_preset().build(optimizer, cfg["total_steps"])
    return optimizer, schedule, preset.grad_clip_norm


def check_gradients(model):
    result = {}
    groups = {"action": model.action}
    for name, encoder in model.visual.encoders.items():
        groups[f"{name}.projection"] = encoder.projection
        if name.startswith("wrist_"):
            groups[f"{name}.backbone"] = encoder.backbone
        else:
            if encoder.backbone.training or any(p.requires_grad or p.grad is not None for p in encoder.backbone.parameters()):
                raise RuntimeError(f"{name} DINOv2 is not frozen in eval")
    seen = set()
    for name, encoder in model.visual.encoders.items():
        ids = {id(p) for p in encoder.parameters()}
        if ids & seen:
            raise RuntimeError(f"Shared parameters in visual stream {name}")
        seen |= ids
    for label, module in groups.items():
        grads = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
        if not grads or not (value := torch.stack(grads).norm().item()) > 0 or not np.isfinite(value):
            raise RuntimeError(f"Invalid gradient for {label}")
        result[label] = value
    return result


def device_batch(batch):
    return tuple(tensor.to("cuda", non_blocking=True) for tensor in batch)


def update(model, iterator, optimizer, schedule, max_grad, cfg, probe=False):
    start = time.monotonic()
    wait = 0.0
    accumulation = cfg["effective_batch_size"] // cfg["micro_batch"]
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device="cuda")
    for _ in range(accumulation):
        before = time.monotonic()
        batch = next(iterator)
        wait += time.monotonic() - before
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(*device_batch(batch))
        if loss.dtype != torch.float32:
            raise RuntimeError(f"DP loss must remain FP32, got {loss.dtype}")
        (loss / accumulation).backward()
        loss_sum += loss.detach()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad, error_if_nonfinite=True)
    gradients = check_gradients(model) if probe else None
    lr, wrist_lr = (p["lr"] for p in optimizer.param_groups)
    optimizer.step()
    schedule.step()
    noise_mse = loss_sum.item() / accumulation
    return {"loss": noise_mse, "noise_mse": noise_mse, "learning_rate": lr,
            "wrist_learning_rate": wrist_lr, "grad_norm": grad_norm.item(),
            "duration": time.monotonic() - start, "data_wait": wait, "gradients": gradients}


@torch.inference_mode()
def validate(model, loader, cfg, should_stop=lambda: False):
    model.eval()
    mse = torch.zeros((), device="cuda")
    normalized = torch.zeros((), device="cuda")
    errors = torch.zeros(cfg["action_dim"], device="cuda")
    count = items = 0
    fixed = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(cfg["seed"])
        for batch in loader:
            if should_stop():
                return None
            images, state, action, pad = device_batch(batch)
            prior = torch.randn(action.shape, device=action.device, generator=fixed, dtype=torch.float32)
            with torch.autocast("cuda", torch.bfloat16):
                visual = model.encode(images)
                batch_mse = model.action.loss(visual, state, action, pad)
                generated = model.action.sample(visual, state, noise=prior)
            start = cfg["n_obs_steps"] - 1
            end = start + cfg["n_action_steps"]
            valid = ~pad[:, start:end]
            truth = action[:, start:end]
            pred = generated[:, start:end]
            normalized += ((pred.float() - model.action.normalize(truth)).abs() * valid.unsqueeze(-1)).sum()
            errors += ((model.action.decode(pred) - truth).abs() * valid.unsqueeze(-1)).sum(dim=(0, 1))
            count += int(valid.sum())
            items += len(state)
            mse += batch_mse * len(state)
    if not items or not count:
        raise RuntimeError("Validation contains no valid samples")
    raw = (errors / count).cpu().tolist()
    loss = mse.item() / items
    result = {
        "loss": loss, "noise_mse": loss, "action_l1": normalized.item() / (count * cfg["action_dim"]),
        "action_mae": sum(raw) / cfg["action_dim"], "samples": items, "valid_actions": count,
        "gripper_mae": raw[7],
    }
    result.update({f"joint_{i + 1}_mae": value for i, value in enumerate(raw[:7])})
    return result


class Speeds:
    def __init__(self):
        self.window = deque(maxlen=100)

    def append(self, metrics):
        self.window.append((metrics["duration"], metrics["data_wait"]))

    def read(self, remaining):
        duration = sum(a for a, _ in self.window)
        speed = len(self.window) / duration if duration else None
        return {"steps_per_second": speed, "data_wait_fraction": sum(b for _, b in self.window) / duration if duration else None,
                "eta_seconds": remaining / speed if speed else None}
