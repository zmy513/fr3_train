"""LeRobot-backed frame windows with audit masks and resumable batch ordering."""
from collections import OrderedDict, defaultdict
import json
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from fr3_act.config import IMAGE_KEYS, ROOT
from lerobot.datasets.lerobot_dataset import LeRobotDataset


class VideoCache:
    def __init__(self, capacity=24):
        self.capacity = capacity
        self.cache = OrderedDict()
        # Release FFmpeg decoder handles before the worker tears down its C++ runtime.
        self._cleanup = Finalize(self, self.cache.clear, exitpriority=10)

    def frames(self, path, indices, fps):
        from torchcodec.decoders import VideoDecoder

        path = str(path)
        decoder = self.cache.pop(path, None)
        if decoder is None:
            decoder = VideoDecoder(path, dimension_order="NCHW", num_ffmpeg_threads=1, seek_mode="approximate")
        self.cache[path] = decoder
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        batch = decoder.get_frames_at(indices=indices)
        reference = torch.tensor(indices, dtype=torch.float64) / fps
        if not torch.allclose(batch.pts_seconds, reference, rtol=0, atol=0.002):
            raise RuntimeError(f"{path}: decoder timestamp mismatch at {indices}")
        return batch.data


def valid_window_lengths(length, invalid, chunk):
    bad = np.asarray(sorted(set(invalid) | {length}), dtype=np.int64)
    start = np.arange(length)
    end = bad[np.searchsorted(bad, start, side="left")]
    return np.minimum(end - start, chunk)


class WindowDataset(Dataset):
    def __init__(self, cfg, split, *, artifact_dir=None, stride=1):
        self.cfg = cfg
        self.task = cfg["task"]
        self.folder = Path(artifact_dir) if artifact_dir else ROOT / "datasets" / self.task
        report = json.loads((self.folder / "dataset_report.json").read_text())
        episodes = [r for r in report["episodes"] if r.get("split") == split]
        episodes.sort(key=lambda r: r["episode_index"])
        if not episodes:
            raise ValueError(f"{self.task}: split {split} is empty")
        self.ds = LeRobotDataset(f"fr3-local/{self.task}", root=self.folder / "lerobot",
                                 episodes=[row["episode_index"] for row in episodes], video_backend="torchcodec",
                                 tolerance_s=0.002)
        view = self.ds.hf_dataset.select_columns(["observation.state", "action"]).with_format("numpy")
        arrays = view[:]
        self.state = torch.from_numpy(np.asarray(arrays["observation.state"]).copy())
        self.action = torch.from_numpy(np.asarray(arrays["action"]).copy())
        self.samples = []
        self.episodes = {}
        self.cache = None
        offset = 0
        for row in episodes:
            n, episode = row["frames"], row["episode_index"]
            lengths = valid_window_lengths(n, row["invalid_rows"], cfg["chunk_size"])
            indices = [i for i in range(0, n, stride) if lengths[i] > 0]
            if not indices:
                indices = [int(np.flatnonzero(lengths > 0)[0])]
            self.samples.extend((episode, i, offset + i, int(lengths[i])) for i in indices)
            self.episodes[episode] = [
                self.ds.root / self.ds.meta.get_video_file_path(episode, key) for key in IMAGE_KEYS
            ]
            offset += n
        if offset != len(self.state) or not self.samples:
            raise ValueError(f"{self.task}: LeRobot rows differ from the audited split")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["cache"] = None
        return state

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        if self.cache is None:
            self.cache = VideoCache()
        by_episode = defaultdict(list)
        items = [None] * len(indices)
        for position, index in enumerate(indices):
            episode, local, row, length = self.samples[index]
            by_episode[episode].append((position, local, row, length))
        chunk = self.cfg["chunk_size"]
        for episode, records in by_episode.items():
            local_indices = [local for _, local, _, _ in records]
            images = [self.cache.frames(path, local_indices, self.ds.fps) for path in self.episodes[episode]]
            for i, (position, local, row, length) in enumerate(records):
                actions = self.action[row + torch.arange(chunk).clamp_max(length - 1)]
                items[position] = (tuple(image[i] for image in images), self.state[row], actions,
                                   torch.arange(chunk) >= length)
        return items


class FixedBatchSampler(Sampler):
    """Batch ordering determined by seed and committed sample count, independent of prefetch."""
    def __init__(self, size, batch_size, seed, consumed=0):
        if size <= 0 or not 0 <= consumed:
            raise ValueError("Invalid sampler size or cursor")
        self.size = size
        self.batch_size = batch_size
        self.seed = seed
        self.consumed = consumed

    def __iter__(self):
        epoch, index = divmod(self.consumed, self.size)
        order = np.random.default_rng(np.random.SeedSequence((self.seed, epoch))).permutation(self.size)
        while True:
            batch = []
            while len(batch) < self.batch_size:
                amount = min(self.batch_size - len(batch), self.size - index)
                batch.extend(order[index:index + amount].tolist())
                index += amount
                if index == self.size:
                    epoch += 1
                    index = 0
                    order = np.random.default_rng(np.random.SeedSequence((self.seed, epoch))).permutation(self.size)
            yield batch
