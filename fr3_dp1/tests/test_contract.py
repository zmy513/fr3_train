"""Focused checks for DP window semantics and the shared cache contract."""
import unittest

import numpy as np
import torch

from dp_baseline.config import STORE, TASKS, config, read_json
from dp_baseline.data import TaskData, action_indices, windows
from dp_baseline.loading import FixedBatchSampler
from dp_baseline.scheduler import observe_rate, predict_finish


class TemporalContract(unittest.TestCase):
    def test_episode_boundaries_and_invalid_intervals(self):
        valid, anchors, stops = windows(8, [3])
        self.assertEqual(valid.tolist(), [True, True, True, False, True, True, True, True])
        self.assertEqual(dict(zip(anchors, stops)), {0: 3, 1: 3, 2: 3, 5: 8, 6: 8, 7: 8})
        indices, masked = action_indices(0, 3, 32)
        self.assertEqual(indices[:6].tolist(), [0, 0, 1, 2, 2, 2])
        self.assertEqual(masked[:6].tolist(), [True, False, False, False, True, True])
        indices, masked = action_indices(7, 8, 32)
        self.assertEqual(indices[:4].tolist(), [6, 7, 7, 7])
        self.assertEqual(masked[:4].tolist(), [False, False, True, True])

    def test_random_order_resumes_from_consumed_examples(self):
        sampler = iter(FixedBatchSampler(size=53, batch_size=16, seed=42))
        for _ in range(3):
            next(sampler)
        original = next(sampler)
        resume = iter(FixedBatchSampler(size=53, batch_size=4, seed=42, consumed=48))
        self.assertEqual(original, sum((next(resume) for _ in range(4)), []))

    def test_eta_simulates_shared_gpu(self):
        todo = {"16mmbar": 100, "gear": 100, "16mmpeg": 100}
        solo = {task: 10 for task in TASKS}
        assignment = {"16mmbar": "gpu", "gear": "gpu"}
        self.assertEqual(predict_finish(todo, {}, {}, solo, ["gpu"]), 30)
        self.assertLess(predict_finish(todo, assignment, {"16mmbar": 6, "gear": 6}, solo, ["gpu"]), 30)
        self.assertGreater(predict_finish(todo, assignment, {"16mmbar": 4, "gear": 4}, solo, ["gpu"]), 30)
        self.assertIsNone(observe_rate([(0, 0), (119, 500)]))
        self.assertEqual(observe_rate([(0, 0), (120, 600)]), 5)


class CacheContract(unittest.TestCase):
    def test_real_cache_rows_windows_and_stats(self):
        if not (STORE / "reports" / "data_audit.json").is_file():
            self.skipTest("Run DP preflight with the private FR3 dataset first")
        for task in TASKS:
            cfg = config(task)
            data = TaskData(cfg)
            report = STORE / "reports" / task
            self.assertEqual(data.fingerprint, read_json(report / "contract.json")["fingerprint"])
            self.assertEqual(data.stats, read_json(report / "normalization_stats.json"))
            self.assertEqual(len(data.validation), 160)
            self.assertEqual({len({i for i, _, _ in data.train}), len({i for i, _, _ in data.validation})}, {90, 10})
            self.assertFalse({i for i, _, _ in data.train} & {i for i, _, _ in data.validation})
            for ep in data.episodes.values():
                valid, anchors, stops = windows(ep.length, ep.invalid)
                for anchor, stop in zip(anchors[::127], stops[::127], strict=True):
                    indices, masked = action_indices(anchor, stop, cfg["horizon"])
                    self.assertTrue(np.all(valid[indices[~masked]]))
                    self.assertTrue(np.all(indices <= stop - 1))
                    self.assertTrue(valid[anchor] and (anchor == 0 or valid[anchor - 1]))
            self.assertTrue(torch.isfinite(data.action).all())
