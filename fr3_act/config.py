"""Project configuration and atomic metadata."""
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("16mmbar", "gear", "16mmpeg")
CAMERAS = ("top", "side", "wrist_left", "wrist_right")
IMAGE_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
UPSTREAM = "6e59779ac4a711155474477e7ab6997d7160ead0"
STORE = Path(os.environ.get("FR3_ACT_STORE", ROOT / ".work" / "act")).expanduser().resolve()


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def config(task):
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    common = read_yaml(ROOT / "configs/common.yaml")
    common.update(read_yaml(ROOT / "configs" / f"{task}.yaml"))
    raw_root = Path(os.environ.get("FR3_RAW_ROOT", ROOT / "raw_data")).expanduser()
    source = os.environ.get(f"FR3_SOURCE_{task.upper()}", raw_root / common["source"])
    common["source"] = str(Path(source).expanduser().resolve())
    common["image_preprocessing"] = read_yaml(ROOT / "configs/image_preprocessing.yaml")
    return common


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
