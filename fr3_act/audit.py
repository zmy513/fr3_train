"""Read-only HDF5 inventory and episode audit shared by conversion and training."""
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import h5py
import hdf5plugin  # noqa: F401 - register the dataset's Zstandard filter
import numpy as np

from fr3_act.config import CAMERAS, ROOT, atomic_json
from fr3_act.hdf5_utils import capture_time, chunks_in_disk_order, parse_success

RGB = ("observations/rgb/top", "observations/rgb/side", "observations/rgb/wrist")
LOW = ("observations/robot_state/q", "observations/robot_state/dq",
       "observations/gripper/gPO", "actions/gello_q", "actions/gello_gripper_cmd")
FIELDS = dict(zip((*RGB, *LOW), (
    ((480, 640, 3), "uint8"), ((480, 640, 3), "uint8"), ((2, 480, 640, 3), "uint8"),
    ((7,), "float64"), ((7,), "float64"), ((), "uint8"), ((7,), "float64"), ((), "float64"),
), strict=True))
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
SEMANTICS = {
    "state": "FR3 joint 1–7 q [rad], dq [rad/s], followed by Robotiq gPO feedback [uint8 count]",
    "action": "Calibrated FR3 absolute joint targets [rad], followed by GELLO opening fraction [0,1]",
    "gripper": "GELLO 0 closed, 1 open. Capture mapping: (1-open_percent)*255. gPO increases as it closes.",
    "camera_color": "RGB (RealSense rgb8; wrist1/front and wrist2/oblique are the left/right aliases)",
    "camera_order": CAMERAS,
    "sync": "HDF5 row alignment retained. Estimated command-to-feedback tracking lag is not hardware clock synchronization.",
    "hardware_control": False,
}


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def metadata(path):
    stat = path.stat()
    row = {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    attrs = {}
    try:
        with h5py.File(path, "r") as source:
            attrs = dict(source.attrs)
            for name in ("capture_start_time", "recording_start_time", "collection_start_time",
                         "capture_timestamp", "start_timestamp", "start_time"):
                if name not in attrs and name in source and isinstance(source[name], h5py.Dataset):
                    if source[name].size == 1:
                        attrs[name] = source[name][()].item() if source[name].ndim else source[name][()]
        row.update(task_name=str(attrs.get("task_name", "")), success=parse_success(attrs.get("success")),
                   frames=int(attrs["total_steps"]), fps=float(attrs["nominal_hz"]))
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        row["metadata_error"] = str(error)
    time, source = capture_time(path, attrs)
    row.update(capture_time=time.isoformat(), time_source=source)
    return time, row


def lowdim(handle):
    values = [handle[key][:] for key in LOW]
    return np.column_stack(values[:3]), np.column_stack(values[3:])


def timebase(handle, frames, nominal):
    for name in ("timestamp", "timestamps", "observations/timestamp", "observations/timestamps"):
        obj = handle.get(name)
        if not isinstance(obj, h5py.Dataset) or obj.shape != (frames,):
            continue
        data = np.asarray(obj[:], dtype=np.float64)
        unit = obj.attrs.get("unit", obj.attrs.get("units", ""))
        if isinstance(unit, bytes):
            unit = unit.decode()
        scale = {"s": 1, "sec": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}.get(str(unit))
        if scale is None and np.isfinite(data).all():
            delta = np.median(np.diff(data))
            scale = next((s for s in (1, 1e-3, 1e-6, 1e-9)
                          if abs(delta * s * nominal - 1) < 0.25), None)
        if scale is not None and np.isfinite(data).all() and np.all(np.diff(data) > 0):
            rel = (data - data[0]) * scale
            return rel, {"source": name, "inferred": False, "measured_hz": float(1 / np.median(np.diff(rel)))}
    return np.arange(frames, dtype=np.float64) / nominal, {
        "source": "nominal_hz", "inferred": True, "measured_hz": None,
    }


def warning_rows(path, n_frames):
    report = path.with_suffix(".build_report.json")
    if not report.is_file():
        return [], [], False
    obj = json.loads(report.read_text())
    if int(obj["exported_rows"]) != n_frames:
        raise ValueError("build report exported_rows differs from HDF5 frame count")
    by_row = {}
    for warning in obj.get("warnings", []):
        idx = int(warning["hdf5_row"])
        if not 0 <= idx < n_frames:
            raise ValueError(f"invalid build report row {idx}")
        by_row.setdefault(idx, set()).add(str(warning["stream"]))
    invalid = sorted(idx for idx, streams in by_row.items()
                     if streams == {"sample_valid"} or any(
                         stream != "sample_valid" and "depth" not in stream and
                         not stream.startswith(("ft300", "xense", "tactile")) for stream in streams))
    return invalid, obj.get("warnings", []), True


def rgb_blocks(handle):
    """Keep a small kernel read-ahead window over the required HDF5 chunks."""
    blocks = chunks_in_disk_order(handle)
    datasets = [handle[key] for key in RGB]
    locations = []
    for stream, start, _ in blocks:
        data = datasets[stream]
        if data.chunks is None or data.chunks[1:] != data.shape[1:] or start % data.chunks[0]:
            locations.append(None)
        else:
            address = data.id.get_chunk_info_by_coord((start,) + (0,) * (data.ndim - 1))
            locations.append((address.byte_offset, address.size))
    with open(handle.filename, "rb", buffering=0) as source:
        fd = source.fileno()
        lookahead = 8
        enabled = hasattr(os, "posix_fadvise")

        def advise(address):
            nonlocal enabled
            if enabled and address:
                try:
                    os.posix_fadvise(fd, *address, os.POSIX_FADV_WILLNEED)
                except OSError:
                    enabled = False

        for address in locations[:lookahead]:
            advise(address)
        for i, (stream, start, end) in enumerate(blocks):
            if i + lookahead < len(locations):
                advise(locations[i + lookahead])
            yield stream, start, end, datasets[stream][start:end]


def full_images(handle, crop_cache=None, preprocessing=None):
    """Hash and check all RGB chunks while following their physical order on disk."""
    digests = [hashlib.blake2b(digest_size=24) for _ in CAMERAS]
    previous = [None] * len(CAMERAS)
    duplicate = [0] * len(CAMERAS)
    blank = set()
    for stream, start, stop, block in rgb_blocks(handle):
        views = ((stream, block),) if stream < 2 else ((2, block[:, 0]), (3, block[:, 1]))
        for camera, frames in views:
            if crop_cache is not None:
                y0, y1, x0, x1 = preprocessing["roi"][CAMERAS[camera]]
                crop_cache[CAMERAS[camera]][start:stop] = frames[:, y0:y1, x0:x1]
            for j, frame in enumerate(frames, start):
                frame = np.ascontiguousarray(frame)
                digest = hashlib.blake2b(memoryview(frame), digest_size=16).digest()
                digests[camera].update(digest)
                duplicate[camera] += digest == previous[camera]
                previous[camera] = digest
                if not frame.any():
                    blank.add(j)
    return [h.hexdigest() for h in digests], dict(zip(CAMERAS, duplicate, strict=True)), sorted(blank)


def cache_location(folder, row, preprocessing):
    identity = (row["path"], row["size_bytes"], row["mtime_ns"], preprocessing["roi"])
    return folder / ".cropped_cache" / (hashlib.sha256(repr(identity).encode()).hexdigest() + ".h5")


def inspect(row, expected_task, verify_images=True, crop_cache=None, preprocessing=None):
    path = Path(row["path"])
    if "metadata_error" in row:
        raise ValueError(row["metadata_error"])
    if row["task_name"] != expected_task or row["success"] is not True:
        raise ValueError(f"source task/success: {row['task_name']!r}/{row['success']!r}")
    n = row["frames"]
    if n < 2 or not np.isfinite(row["fps"]) or row["fps"] <= 0:
        raise ValueError("invalid episode length or frequency")
    with h5py.File(path, "r", rdcc_nbytes=32 * 2**20) as h:
        schema = {}
        for name, (shape, dtype) in FIELDS.items():
            dataset = h[name]
            schema[name] = {"shape": list(dataset.shape), "dtype": str(dataset.dtype)}
            if dataset.shape != (n, *shape) or dataset.dtype != np.dtype(dtype):
                raise ValueError(f"{name}: {dataset.shape}/{dataset.dtype}, expected {(n, *shape)}/{dtype}")
        order = tuple(h[RGB[2]].attrs.get("camera_names", ()))
        order = tuple(x.decode() if isinstance(x, bytes) else str(x) for x in order)
        if order != ("wrist1", "wrist2"):
            raise ValueError(f"Unverified wrist order {order!r}")
        state, action = lowdim(h)
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError("non-finite low-dimensional observation or action")
        abnormal = ((state[:, :7] < Q_MIN) | (state[:, :7] > Q_MAX)).any(axis=1)
        abnormal |= (np.abs(state[:, 7:14]) > DQ_MAX).any(axis=1)
        abnormal |= ((action[:, :7] < Q_MIN) | (action[:, :7] > Q_MAX)).any(axis=1)
        abnormal |= (action[:, 7] < 0) | (action[:, 7] > 1)
        bad, warnings, has_report = warning_rows(path, n)
        invalid = set(bad) | set(np.flatnonzero(abnormal).tolist())
        _, clock = timebase(h, n, row["fps"])
        temporary = crop_cache.with_suffix(".pending") if crop_cache is not None else None
        if temporary:
            temporary.parent.mkdir(exist_ok=True)
        try:
            with h5py.File(temporary, "w") if temporary else nullcontext() as cached:
                if cached is not None:
                    shape = (*preprocessing["crop_hw"], 3)
                    for camera in CAMERAS:
                        cached.create_dataset(camera, shape=(n, *shape), dtype=np.uint8, chunks=(min(n, 8), *shape),
                                              **hdf5plugin.Zstd(clevel=1))
                image_hashes, dup_images, blank = full_images(h, cached, preprocessing) if verify_images else ([], {}, [])
            if temporary:
                temporary.replace(crop_cache)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
        invalid.update(blank)
    if len(invalid) == n:
        raise ValueError("all episode rows are invalid")
    low_hash = hashlib.sha256(np.concatenate((state, action), axis=1).astype("<f8").tobytes()).hexdigest()
    valid = ~np.isin(np.arange(n), list(invalid))
    lag_scores = []
    for lag in range(min(31, n // 2 + 1)):
        a, q = action[:n-lag, :7], state[lag:, :7]
        keep = valid[:n-lag] & valid[lag:]
        lag_scores.append(float(np.mean((a[keep] - q[keep]) ** 2)) if keep.any() else float("inf"))
    return {
        "fields": schema, "camera_order": order, "clock": clock, "invalid_rows": sorted(invalid),
        "build_report_present": has_report, "warnings": warnings, "blank_image_rows": blank,
        "range_violation_rows": np.flatnonzero(abnormal).tolist(), "lowdim_sha256": low_hash,
        "image_hashes": image_hashes, "adjacent_image_duplicates": dup_images,
        "adjacent_lowdim_duplicates": int(np.logical_and(np.all(state[1:] == state[:-1], axis=1),
            np.all(action[1:] == action[:-1], axis=1)).sum()),
        "tracking_lag_frames": int(np.argmin(lag_scores)),
        "state_min": state.min(0).tolist(), "state_max": state.max(0).tolist(),
        "action_min": action.min(0).tolist(), "action_max": action.max(0).tolist(),
    }


def normalization(episodes):
    values = {key: [] for key in ("observation.state", "action")}
    for row in episodes:
        with h5py.File(row["path"], "r") as h:
            state, action = lowdim(h)
        keep = ~np.isin(np.arange(len(state)), row["invalid_rows"])
        for key, array in zip(values, (state, action), strict=True):
            values[key].append(array[keep])
    result = {}
    for key, batches in values.items():
        arr = np.concatenate(batches).astype(np.float32).astype(np.float64)
        result[key] = {
            "mean": arr.mean(0).tolist(), "std": arr.std(0).tolist(),
            "min": arr.min(0).tolist(), "max": arr.max(0).tolist(), "count": [len(arr)],
        }
    return result


def run(cfg):
    task = cfg["task"]
    dest = ROOT / "datasets" / task
    root = Path(cfg["source"])
    entries = root.rglob("*") if cfg["recursive"] else root.iterdir()
    candidates = [metadata(p) for p in entries if p.is_file() and not p.is_symlink()
                  and p.suffix.lower() in {".hdf5", ".h5", ".hd5"}]
    candidates.sort(key=lambda pair: (pair[0], pair[1]["path"]), reverse=True)
    rows = [row for _, row in candidates]
    write_csv(dest / "inventory.csv", rows)
    cache_path = dest / "audit_progress.json"
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    accepted, scanned, unavailable, replacement = [], [], [], []
    low_seen, image_seen = set(), set()
    for rank, row in enumerate(rows, 1):
        if rank > 100 and len(accepted) == 100:
            break
        row = dict(row, recency_rank=rank, originally_latest_100=rank <= 100)
        stamp = f"{row['size_bytes']}:{row['mtime_ns']}"
        sidecar = Path(row["path"]).with_suffix(".build_report.json")
        if sidecar.is_file():
            stamp += f":{sidecar.stat().st_mtime_ns}"
        cached = cache.get(row["path"], {})
        if cached.get("stamp") == stamp:
            result = cached["result"]
        else:
            try:
                path = cache_location(dest, row, cfg["image_preprocessing"]) if (
                    shutil.disk_usage(dest).free > 45 * 2**30
                ) else None
                result = inspect(row, cfg["source_task_name"], crop_cache=path,
                                 preprocessing=cfg["image_preprocessing"])
            except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
                result = {"error": str(error)}
            cache[row["path"]] = {"stamp": stamp, "result": result}
            atomic_json(cache_path, cache)
        image_digest = tuple(result.get("image_hashes", ()))
        duplicate = result.get("lowdim_sha256") in low_seen or image_digest in image_seen
        if "error" in result or duplicate:
            row.update(status="rejected", reason=result.get("error", "duplicate image or low-dimensional episode"))
            if rank <= 100:
                unavailable.append(row["path"])
        else:
            row.update(status="accepted", invalid_rows=result["invalid_rows"], result=result)
            low_seen.add(result["lowdim_sha256"])
            image_seen.add(image_digest)
            if rank > 100:
                original = unavailable[len(replacement)]
                replacement.append({"excluded": original, "substitute": row["path"]})
                row["replaces"] = original
            accepted.append(row)
        scanned.append(row)
        print(f"{task} audit {rank}/{min(100 + len(unavailable), len(rows))} {row['status']} "
              f"{Path(row['path']).name} {row.get('reason', '')}", flush=True)

    manifest = {"task": task, "seed": cfg["seed"], "source": str(root), "candidate_count": len(rows),
                "latest_100": [row["path"] for row in rows[:100]], "episodes": scanned,
                "replacements": replacement, "semantics": SEMANTICS, "ready": len(accepted) == 100}
    if len(accepted) == 100:
        rates = {row["fps"] for row in accepted}
        if len(rates) != 1 or not next(iter(rates)).is_integer():
            raise ValueError(f"LeRobot requires one supported integer FPS per dataset: {rates}")
        permutation = np.random.default_rng(cfg["seed"]).permutation(100)
        by_split = {}
        for split, numbers in (("train", permutation[:90]), ("validation", permutation[90:])):
            by_split[split] = []
            for i in numbers:
                row = accepted[int(i)]
                row["split"] = split
                row["episode_index"] = len(by_split["train"]) + (len(by_split["validation"]) if split == "validation" else 0)
                by_split[split].append({"path": row["path"], "episode_index": row["episode_index"],
                                        "lowdim_sha256": row["result"]["lowdim_sha256"]})
        atomic_json(dest / "dataset_split.json", {
            "task": task, "seed": cfg["seed"], "train": by_split["train"],
            "validation": by_split["validation"], "test": [],
        })
        atomic_json(dest / "normalization_stats.json", normalization([row for row in accepted if row["split"] == "train"]))
    write_csv(dest / "selected_episodes.csv", [
        {key: value for key, value in row.items() if key != "result"} for row in scanned
    ])
    atomic_json(dest / "dataset_report.json", manifest)
    if not manifest["ready"]:
        raise RuntimeError(f"{task}: only {len(accepted)} qualified episodes from allowed files")
    return manifest
