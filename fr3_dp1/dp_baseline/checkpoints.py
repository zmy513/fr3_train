"""Atomic DP-only checkpoint transactions and inference exports."""
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
import yaml

from dp_baseline.config import GIB, atomic_json, now


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_torch(path, data):
    with path.open("wb") as output:
        torch.save(data, output)
        output.flush()
        os.fsync(output.fileno())


def sync_text(path, text):
    with path.open("w") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())


def pack(model, optimizer, schedule, progress, cfg):
    return {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "lr_scheduler": schedule.state_dict(),
        "global_step": progress["step"], "progress": dict(progress), "config": cfg,
        "precision": {"autocast": cfg["precision"], "grad_scaler": None},
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }


def restore(path, model, optimizer, schedule, cfg):
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    architecture = ("task", "fingerprint", "seed", "total_steps", "effective_batch_size",
                    "resolved_diffusion", "global_cond_dim", "precision", "image_preprocessing", "validation_fingerprint")
    for key in architecture:
        if saved["config"][key] != cfg[key]:
            raise ValueError(f"Incompatible checkpoint, {key}: {path}")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["lr_scheduler"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"])
    if saved["global_step"] != saved["progress"]["step"]:
        raise ValueError("Checkpoint counters disagree")
    return saved["progress"]


def checkpoint_metadata(destination, cfg, stats, schema, model, step):
    sync_text(destination / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))
    sync_text(destination / "image_preprocessing.yaml", yaml.safe_dump(cfg["image_preprocessing"], sort_keys=False))
    atomic_json(destination / "normalization_stats.json", stats)
    atomic_json(destination / "scheduler_config.json", model.action.schedulers())
    atomic_json(destination / "feature_schema.json", schema)
    atomic_json(destination / "bundle.json", {"task": cfg["task"], "step": step, "created": now()})
    sync_dir(destination)


def deployment_files(destination, cfg, stats, schema, model, step):
    for name, weights in (
        ("full_policy.pt", model.state_dict()),
        ("visual_encoder.pt", model.visual.state_dict()),
        ("action_policy.pt", model.action.state_dict()),
    ):
        write_torch(destination / name, weights)
    checkpoint_metadata(destination, cfg, stats, schema, model, step)


def set_link(root, name, target):
    link = root / name
    if link.exists() and not link.is_symlink():
        raise ValueError(f"Unmanaged checkpoint directory: {link}")
    scratch = root / f".{name}.{os.getpid()}.link"
    scratch.unlink(missing_ok=True)
    scratch.symlink_to(target.name)
    scratch.replace(link)
    sync_dir(root)


def publish(root, names, save, model, cfg, stats, schema):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    step = save["global_step"]
    original = {p.resolve() for p in root.iterdir() if p.is_symlink()}
    deployed = bool({"best", "final"}.intersection(names))
    weight_bytes = sum(p.numel() * p.element_size() for p in model.state_dict().values())
    adam_bytes = sum(p.numel() * p.element_size() * 2 for p in model.parameters() if p.requires_grad)
    transfer_bytes = weight_bytes + adam_bytes + (2 * weight_bytes if deployed else 0)
    if shutil.disk_usage(root).free < transfer_bytes * 1.1 + 8 * GIB:
        raise OSError(f"Insufficient free space to safely write checkpoint at {root}")

    target = Path(tempfile.mkdtemp(dir=root, prefix=f".snapshot-{step:06d}-"))
    try:
        write_torch(target / "training_state.pt", save)
        if deployed:
            deployment_files(target, cfg, stats, schema, model, step)
        else:
            checkpoint_metadata(target, cfg, stats, schema, model, step)
        sync_dir(target)
        for name in names:
            set_link(root, name, target)
    except BaseException:
        if not any(p.is_symlink() and p.resolve() == target for p in root.iterdir()):
            shutil.rmtree(target)
        raise
    current = {p.resolve() for p in root.iterdir() if p.is_symlink()}
    for expired in original - current:
        if expired.parent == root and expired.name.startswith(".snapshot-"):
            shutil.rmtree(expired)
    with (root / "checkpoint_history.jsonl").open("a") as output:
        import json
        print(json.dumps({"step": step, "names": sorted(names), "time": now(), "bytes_reserved": transfer_bytes}),
              file=output)
    return target
