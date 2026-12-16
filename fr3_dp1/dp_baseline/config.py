"""Isolated DP paths and experiment configuration."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ACT_ROOT = ROOT.parent
ACT_STORE = Path(os.environ.get("FR3_ACT_STORE", ACT_ROOT / ".work" / "act")).expanduser().resolve()
STORE = Path(os.environ.get("FR3_DP_STORE", ACT_ROOT / ".work" / "dp")).expanduser().resolve()
TASKS = ("16mmbar", "gear", "16mmpeg")
CAMERAS = ("top", "side", "wrist_left", "wrist_right")
IMAGE_KEYS = tuple(f"observation.images.{camera}" for camera in CAMERAS)
UPSTREAM = "6e59779ac4a711155474477e7ab6997d7160ead0"
ASSET_ROOT = ACT_ROOT / ".cache"
GIB = 2**30


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text())


def config(task):
    if task not in TASKS:
        raise ValueError(f"Unknown DP task: {task}")
    cfg = yaml.safe_load((ROOT / "configs/common.yaml").read_text())
    cfg.update(task=task, image_preprocessing=yaml.safe_load((ROOT / "configs/image_preprocessing.yaml").read_text()))
    return cfg


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


@contextmanager
def lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield
