"""Atomic checkpoint publication and resumable training state."""
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
from yaml import safe_dump

from fr3_act.config import atomic_json


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch(path, state):
    destination = Path(path)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
            temp.replace(destination)
            sync_directory(destination.parent)
        finally:
            temp.unlink(missing_ok=True)


def state_for(model, optimizer, scheduler, scaler, progress, cfg):
    return {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(), "progress": dict(progress), "config": cfg,
        "random": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def load_state(path, model, optimizer, scheduler, scaler, cfg):
    state = torch.load(path, map_location="cpu", weights_only=False)
    prior = state["config"]
    for key in ("task", "dataset_fingerprint", "effective_batch_size", "total_steps", "seed"):
        if prior[key] != cfg[key]:
            raise ValueError(f"Refusing incompatible training resume: {key} differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if prior["precision"] == cfg["precision"]:
        scaler.load_state_dict(state["scaler"])
    else:
        print(f"RESUME_PRECISION_CHANGE from={prior['precision']} to={cfg['precision']}; "
              "gradient scaler initialized for the new device", flush=True)
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    return state["progress"]


def publish(root, name, state, model, cfg, stats, *, deployment):
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    target = root / name
    if not deployment:
        target.mkdir(exist_ok=True)
        atomic_torch(target / "training_state.pt", state)
    else:
        if target.exists() and not target.is_symlink():
            raise ValueError(f"Checkpoint destination is not managed by this run: {target}")
        previous = target.resolve() if target.is_symlink() else None
        generation = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
        try:
            atomic_torch(generation / "training_state.pt", state)
            atomic_torch(generation / "full_policy.pt", model.state_dict())
            atomic_torch(generation / "visual_encoder.pt", model.visual.state_dict())
            atomic_torch(generation / "action_policy.pt", model.action.state_dict())
            atomic_json(generation / "normalization_stats.json", stats)
            for path, value in (("config.yaml", cfg), ("image_preprocessing.yaml", cfg["image_preprocessing"])):
                with (generation / path).open("w") as file:
                    safe_dump(value, file, sort_keys=False)
                    file.flush()
                    os.fsync(file.fileno())
            sync_directory(generation)
            link = root / f".{name}.link-{os.getpid()}"
            link.symlink_to(generation.name)
            link.replace(target)
            sync_directory(root)
        except BaseException:
            if not target.is_symlink() or target.resolve() != generation:
                shutil.rmtree(generation)
            raise
        if previous is not None and previous != generation and previous.parent == root.resolve() and previous.name.startswith(f".{name}-"):
            shutil.rmtree(previous)
    with (root / "checkpoint_history.jsonl").open("a") as f:
        f.write(json.dumps({
            "name": name, "step": state["progress"]["step"],
            "timestamp": datetime.now().astimezone().isoformat(), "deployment": deployment,
        }) + "\n")
