"""Read audited LeRobot v3 cache files with DP's two-frame temporal indexing."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from dp_baseline.config import CAMERAS, IMAGE_KEYS, ROOT, read_json
from dp_baseline.loading import VideoCache


def windows(num_frames, invalid_rows):
    valid = np.ones(num_frames, dtype=bool)
    bad = np.array(sorted(set(invalid_rows)), dtype=np.int64)
    valid[bad] = False
    prior_valid = np.r_[True, valid[:-1]]
    anchors = np.flatnonzero(valid & prior_valid)
    stops = np.r_[bad, num_frames]
    return valid, anchors, stops[np.searchsorted(stops, anchors)]


def action_indices(anchor, stop, horizon):
    requested = np.arange(anchor - 1, anchor - 1 + horizon)
    return np.clip(requested, 0, stop - 1), (requested < 0) | (requested >= stop)


def tables(directory, columns=None):
    paths = sorted(Path(directory).rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet files in {directory}")
    return pa.concat_tables([pq.read_table(path, columns=columns) for path in paths])


def tensor_column(table, key, width):
    array = table[key].combine_chunks()
    data = np.asarray(array.values.to_numpy(), dtype=np.float32).reshape(len(array), width).copy()
    if not np.isfinite(data).all():
        raise ValueError(f"{key} contains non-finite values")
    return torch.from_numpy(data)


@dataclass
class Episode:
    index: int
    begin: int
    length: int
    split: str
    invalid: list
    paths: tuple
    video_offsets: tuple


class TaskData:
    def __init__(self, cfg, folder=None):
        task = cfg["task"]
        self.folder = Path(folder) if folder is not None else ROOT / "datasets" / task
        self.root = self.folder / "lerobot"
        report_path = self.folder / "dataset_report.json"
        audited = read_json(report_path)
        episodes = read_json(self.folder / "dataset_split.json")
        conversion = read_json(self.folder / "conversion_report.json")
        self.source_fingerprint = hashlib.sha256(report_path.read_bytes()).hexdigest()
        if (not audited["ready"] or conversion["dataset_fingerprint"] != self.source_fingerprint
                or len(episodes["train"]) != 90 or len(episodes["validation"]) != 10 or episodes["test"]):
            raise ValueError(f"{task}: ACT cache and split disagree")
        self.fingerprint = hashlib.sha256(b"".join(
            (self.folder / name).read_bytes()
            for name in ("dataset_report.json", "dataset_split.json", "selected_episodes.csv", "conversion_report.json")
        )).hexdigest()
        self.replacements = audited["replacements"]

        by_split = {}
        paths = set()
        low_hashes = set()
        for split in ("train", "validation"):
            for entry in episodes[split]:
                i, path, sha = entry["episode_index"], entry["path"], entry["lowdim_sha256"]
                if i in by_split or path in paths or sha in low_hashes:
                    raise ValueError(f"{task}: duplicate or leaked episode {i}")
                by_split[i] = (split, path)
                paths.add(path)
                low_hashes.add(sha)
        with (self.folder / "selected_episodes.csv").open(newline="") as file:
            listed = {int(r["episode_index"]): (r["split"], r["path"]) for r in csv.DictReader(file) if r["split"]}
        if listed != by_split:
            raise ValueError(f"{task}: selected CSV and split disagree")
        audited_rows = {r["episode_index"]: r for r in audited["episodes"] if "episode_index" in r}

        info = read_json(self.root / "meta/info.json")
        self.fps = info["fps"]
        features = info["features"]
        if (
            self.fps != 30 or info["total_episodes"] != 100
            or features["observation.state"]["shape"] != [cfg["state_dim"]]
            or features["action"]["shape"] != [cfg["action_dim"]]
            or any(features[k]["shape"] != [*cfg["image_preprocessing"]["crop_hw"], 3]
                   or features[k]["dtype"] != "video" for k in IMAGE_KEYS)
        ):
            raise ValueError(f"{task}: unexpected LeRobot schema")
        self.schema = {
            "format": info["codebase_version"], "fps": self.fps, "camera_order": list(CAMERAS),
            "state_fields": features["observation.state"]["names"], "action_fields": features["action"]["names"],
            "visual_input": [cfg["n_obs_steps"], 4, 3, *cfg["image_preprocessing"]["crop_hw"]],
            "state_dim": cfg["state_dim"], "action_dim": cfg["action_dim"],
            "semantics": audited["semantics"],
        }
        numeric = tables(self.root / "data", ["index", "episode_index", "frame_index", "timestamp",
                                            "observation.state", "action"]).sort_by("index")
        total = len(numeric)
        if total != info["total_frames"] or not np.array_equal(numeric["index"].to_numpy(), np.arange(total)):
            raise ValueError(f"{task}: LeRobot frame index discontinuity")
        self.state = tensor_column(numeric, "observation.state", cfg["state_dim"])
        self.action = tensor_column(numeric, "action", cfg["action_dim"])
        idx, frame, timestamp = (numeric[k].to_numpy() for k in ("episode_index", "frame_index", "timestamp"))

        self.episodes = {}
        train_valid = np.zeros(total, dtype=bool)
        self.train, self.validation = [], []
        valid_lengths = {}
        next_row = 0
        for meta in tables(self.root / "meta/episodes").sort_by("episode_index").to_pylist():
            i, n, begin = meta["episode_index"], meta["length"], meta["dataset_from_index"]
            row = audited_rows[i]
            split, source = by_split[i]
            if row["split"] != split or row["path"] != source or row["frames"] != n or begin != next_row:
                raise ValueError(f"{task}: episode metadata mismatch {i}")
            next_row = begin + n
            view = slice(begin, next_row)
            if (not np.all(idx[view] == i) or not np.array_equal(frame[view], np.arange(n))
                    or not np.allclose(timestamp[view], frame[view] / self.fps, atol=0.002, rtol=0)):
                raise ValueError(f"{task}: frame ordering or 30 Hz timebase mismatch {i}")
            video_paths, offsets = [], []
            for key in IMAGE_KEYS:
                prefix = f"videos/{key}"
                video_paths.append(self.root / info["video_path"].format(
                    video_key=key, chunk_index=meta[f"{prefix}/chunk_index"], file_index=meta[f"{prefix}/file_index"]
                ))
                offsets.append(round(meta[f"{prefix}/from_timestamp"] * self.fps))
            if not all(path.is_file() for path in video_paths):
                raise FileNotFoundError(f"{task}: episode {i} has missing video")
            invalid = sorted(set(row["invalid_rows"]))
            if any(x < 0 or x >= n for x in invalid):
                raise ValueError(f"{task}: invalid audit mask for episode {i}")
            self.episodes[i] = Episode(i, begin, n, split, invalid, tuple(video_paths), tuple(offsets))
            valid, anchors, stops = windows(n, invalid)
            valid_lengths[i] = len(anchors)
            samples = list(zip([i] * len(anchors), anchors.tolist(), stops.tolist(), strict=True))
            if split == "train":
                train_valid[view] = valid
                self.train.extend(samples)
            else:
                count = cfg["val_windows_per_episode"]
                if len(samples) < count:
                    raise ValueError(f"{task}: fewer than {count} valid anchors in episode {i}")
                self.validation.extend(samples[k] for k in np.linspace(0, len(samples) - 1, count, dtype=int))
        if set(self.episodes) != set(by_split) or next_row != total:
            raise ValueError(f"{task}: incomplete episode metadata")
        self.valid_lengths = valid_lengths
        self.stats = {}
        for key, data in (("observation.state", self.state), ("action", self.action)):
            fit = data[torch.from_numpy(train_valid)]
            self.stats[key] = {"min": fit.amin(0).tolist(), "max": fit.amax(0).tolist(), "count": len(fit)}

    def audit(self):
        return {
            "cache": str(self.root.resolve()), "fingerprint": self.fingerprint, "act_fingerprint": self.source_fingerprint,
            "frames": len(self.state), "episodes": len(self.episodes),
            "split_counts": {key: sum(e.split == key for e in self.episodes.values()) for key in ("train", "validation")},
            "masked_frames": sum(len(e.invalid) for e in self.episodes.values()), "replacements": self.replacements,
            "train_windows": len(self.train), "val_windows": len(self.validation), "feature_schema": self.schema,
        }


class Windows(Dataset):
    def __init__(self, data, cfg, split):
        self.episodes = data.episodes
        self.state, self.action = data.state, data.action
        self.fps = data.fps
        self.horizon = cfg["horizon"]
        self.samples = data.train if split == "train" else data.validation
        self.cache = None

    def __getstate__(self):
        return dict(self.__dict__, cache=None)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        if self.cache is None:
            self.cache = VideoCache()
        groups = defaultdict(list)
        results = [None] * len(indices)
        for pos, index in enumerate(indices):
            episode, anchor, stop = self.samples[index]
            groups[episode].append((pos, anchor, stop))
        for index, group in groups.items():
            episode = self.episodes[index]
            needed = sorted({i for _, anchor, _ in group for i in (max(0, anchor - 1), anchor)})
            lookup = {frame: i for i, frame in enumerate(needed)}
            images = [self.cache.frames(path, [i + offset for i in needed], self.fps)
                      for path, offset in zip(episode.paths, episode.video_offsets, strict=True)]
            for pos, anchor, stop in group:
                obs = [max(0, anchor - 1), anchor]
                history = [lookup[i] for i in obs]
                action, pad = action_indices(anchor, stop, self.horizon)
                results[pos] = (
                    torch.stack([image[history] for image in images], dim=1),
                    self.state[[episode.begin + i for i in obs]],
                    self.action[action + episode.begin],
                    torch.from_numpy(pad),
                )
        return results
