"""CUDA ACT updates and deterministic offline validation."""
import contextlib
import fcntl
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from fr3_act.dataset import FixedBatchSampler


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def precision_for_gpu():
    return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


def autocast(precision):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    return torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)


def cuda_probe():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    a = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    trace = (a @ a.T).trace().item()
    if trace != 1240:
        raise RuntimeError(f"Unexpected CUDA matrix result {trace}")
    return {"device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "trace": trace,
            "available": True, "precision": precision_for_gpu()}


def worker_settings(worker):
    torch.set_num_threads(1)


def loader(dataset, cfg, *, consumed=None):
    workers = cfg["loader_workers"]
    generator = torch.Generator().manual_seed(cfg["seed"])
    args = {"num_workers": workers, "pin_memory": True, "worker_init_fn": worker_settings,
            "generator": generator, "persistent_workers": workers > 0}
    if workers:
        # Multiprocessing appends a private socket name to TMPDIR on Linux.
        if len(os.fsencode(tempfile.gettempdir())) > 64:
            os.environ["TMPDIR"] = "/tmp"
            tempfile.tempdir = "/tmp"
        args.update(prefetch_factor=2, multiprocessing_context="spawn", timeout=120)
    if consumed is None:
        return DataLoader(dataset, batch_size=cfg["micro_batch"], **args)
    sampler = FixedBatchSampler(len(dataset), cfg["micro_batch"], cfg["seed"], consumed)
    return DataLoader(dataset, batch_sampler=sampler, **args)


def gpu_batch(batch, normalize):
    images, state, action, pad = batch
    images = tuple(image.to("cuda", non_blocking=True) for image in images)
    state = normalize.state(state.to("cuda", non_blocking=True))
    action = action.to("cuda", non_blocking=True)
    pad = pad.to("cuda", non_blocking=True)
    return images, state, action, normalize.action(action), pad


def optimizer_for(model, cfg):
    preset = model.action.cfg.get_optimizer_preset()
    backbone = [p for key in ("wrist_left", "wrist_right")
                for p in model.visual.encoders[key].backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    remaining = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    return preset.build([{"params": remaining, "name": "act_and_visual_heads"},
                         {"params": backbone, "lr": cfg["resnet_lr"], "name": "resnet18_backbones"}]), preset


def scheduler_for(optimizer, cfg):
    warmup, total = cfg["warmup_steps"], cfg["total_steps"]
    end = cfg["final_lr_ratio"]

    def multiplier(completed):
        update = min(total, completed + 1)
        if update <= warmup:
            return update / warmup
        position = (update - warmup) / (total - warmup)
        return end + 0.5 * (1 - end) * (1 + math.cos(math.pi * position))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def masked_errors(normalize, prediction, action, pad):
    error = (normalize.decode(prediction.float()) - action).abs()
    valid = ~pad
    return (error * valid.unsqueeze(-1)).sum(dim=(0, 1)), valid.sum()


def verify_gradients(model):
    trainable = {"action": list(model.action.parameters())}
    for name, encoder in model.visual.encoders.items():
        trainable[f"{name}.projection"] = list(encoder.projection.parameters())
        if name.startswith("wrist_"):
            trainable[f"{name}.backbone"] = list(encoder.backbone.parameters())
        elif any(p.requires_grad or p.grad is not None for p in encoder.backbone.parameters()):
            raise RuntimeError(f"{name} DINOv2 backbone is unexpectedly trainable")
    checks = {}
    for label, parameters in trainable.items():
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            raise RuntimeError(f"Missing gradients for {label}")
        norm = torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads])).item()
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"Invalid {label} gradient norm: {norm}")
        checks[label] = norm
    return checks


def update(model, optimizer, preset, scheduler, scaler, batches, normalize, cfg, check_grad=False):
    accum = cfg["effective_batch_size"] // cfg["micro_batch"]
    loading = 0.0
    cached = []
    for _ in range(accum):
        start = time.monotonic()
        cached.append(next(batches))
        loading += time.monotonic() - start

    for attempt in range(12):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device="cuda")
        error, valid = torch.zeros(cfg["action_dim"], device="cuda"), torch.zeros((), device="cuda")
        for batch in cached:
            images, state, raw_action, action, padding = gpu_batch(batch, normalize)
            with autocast(cfg["precision"]):
                prediction, posterior = model.predict_with_latent(
                    images, state, action, padding, cropped=True, posterior=True
                )
                loss, l1, kl = model.action.loss(prediction, posterior, action, padding)
            scaler.scale(loss / accum).backward()
            with torch.no_grad():
                totals += torch.stack((loss.detach(), l1.detach(), kl.detach()))
                diff, count = masked_errors(normalize, prediction.detach(), raw_action, padding)
                error += diff
                valid += count
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), preset.grad_clip_norm, error_if_nonfinite=False)
        if not scaler.is_enabled() and not torch.isfinite(norm).item():
            raise FloatingPointError(f"Non-finite CUDA gradient norm {norm}")
        lr = [group["lr"] for group in optimizer.param_groups]
        scale = scaler.get_scale()
        checks = verify_gradients(model) if check_grad and torch.isfinite(norm).item() else None
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= scale:
            scheduler.step()
            result = (totals / accum).detach().cpu().tolist()
            return {"loss": result[0], "l1": result[1], "kl": result[2], "lr": lr,
                    "grad_norm": norm.item(), "errors": (error / valid.clamp_min(1)).cpu().tolist(),
                    "loading_seconds": loading, "fp16_retries": attempt, "gradient_check": checks}
    raise FloatingPointError("FP16 scaler skipped 12 consecutive attempts at the same optimizer update")


@torch.inference_mode()
def validate(model, batches, normalize, cfg):
    model.eval()
    posterior_totals = torch.zeros(3, device="cuda")
    state_count, masks = 0, torch.zeros((), device="cuda")
    action_norm, action_raw = torch.zeros((), device="cuda"), torch.zeros(cfg["action_dim"], device="cuda")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(cfg["seed"])
        for batch in batches:
            images, state, raw_action, action, pad = gpu_batch(batch, normalize)
            with autocast(cfg["precision"]):
                features = model.visual(*images, cropped=True)
                infer = model.action(features, state)
                recon, latent = model.action.predict_with_latent(features, state, action, pad, posterior=True)
                loss, l1, kl = model.action.loss(recon, latent, action, pad)
            posterior_totals += torch.stack((loss, l1, kl)) * len(state)
            err, valid = masked_errors(normalize, infer, raw_action, pad)
            action_raw += err
            masks += valid
            action_norm += ((infer.float() - action).abs() * ~pad.unsqueeze(-1)).sum()
            state_count += len(state)
    if state_count == 0 or masks.item() == 0:
        raise ValueError("Empty validation")
    loss, l1, kl = (posterior_totals / state_count).cpu().tolist()
    return {"loss": loss, "l1": l1, "kl": kl,
            "prior_normalized_l1": (action_norm / (masks * cfg["action_dim"])).item(),
            "errors": (action_raw / masks).cpu().tolist(),
            "samples": state_count, "action_elements": int(masks.item()) * cfg["action_dim"]}


@contextlib.contextmanager
def lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)
