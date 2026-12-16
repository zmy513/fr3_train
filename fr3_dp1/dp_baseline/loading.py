"""Video decoding and deterministic sampling reused from the FR3 ACT data loader."""
from collections import OrderedDict
from multiprocessing.util import Finalize

import numpy as np
import torch
from torch.utils.data import Sampler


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


class FixedBatchSampler(Sampler):
    """Batch ordering determined by seed and committed sample count, independent of prefetch."""
    def __init__(self, size, batch_size, seed, consumed=0, num_batches=None):
        if size <= 0 or not 0 <= consumed:
            raise ValueError("Invalid sampler size or cursor")
        self.size = size
        self.batch_size = batch_size
        self.seed = seed
        self.consumed = consumed
        self.num_batches = num_batches
        self.stopped = False

    def stop(self):
        self.stopped = True

    def __iter__(self):
        epoch, index = divmod(self.consumed, self.size)
        order = np.random.default_rng(np.random.SeedSequence((self.seed, epoch))).permutation(self.size)
        batches = 0
        while not self.stopped and (self.num_batches is None or batches < self.num_batches):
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
            batches += 1
