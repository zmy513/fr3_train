"""Exercise DP checkpoint transactions and the ACT interlock without CUDA."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dp_baseline import guard
from dp_baseline.checkpoints import pack, publish, restore
from dp_baseline.config import TASKS
from dp_baseline.scheduler import Scheduler
from dp_baseline.thermal import ThermalPacing


class TinyAction(nn.Linear):
    def schedulers(self):
        return {"training_ddpm": {}, "inference_ddim": {}}


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(2, 2)
        self.action = TinyAction(2, 1)

    def forward(self, x):
        return self.action(self.visual(x))


class CheckpointTest(unittest.TestCase):
    def test_export_aliases_and_full_resume(self):
        cfg = {
            "task": "16mmbar", "fingerprint": "fixture", "seed": 42, "total_steps": 250000,
            "effective_batch_size": 16, "resolved_diffusion": {}, "global_cond_dim": 1054,
            "precision": "bf16", "image_preprocessing": {}, "validation_fingerprint": "fixture",
        }
        model = TinyPolicy()
        optim = torch.optim.Adam(model.parameters())
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1)
        model(torch.ones(1, 2)).square().mean().backward()
        optim.step()
        schedule.step()
        progress = {"step": 250000, "consumed": 4000000, "last_validation": 250000}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            expected_state = {k: v.clone() for k, v in model.state_dict().items()}
            with patch("dp_baseline.checkpoints.shutil.disk_usage", return_value=SimpleNamespace(free=16 * 2**30)):
                target = publish(root, ["step_250000", "final", "best", "latest"],
                                 pack(model, optim, schedule, progress, cfg), model, cfg, {}, {})
            self.assertTrue(all((root / name).resolve() == target
                                for name in ("step_250000", "final", "best", "latest")))
            for name in ("full_policy.pt", "visual_encoder.pt", "action_policy.pt", "config.yaml",
                         "normalization_stats.json", "image_preprocessing.yaml", "scheduler_config.json",
                         "feature_schema.json", "training_state.pt"):
                self.assertTrue((target / name).is_file())
            fresh = TinyPolicy()
            opt = torch.optim.Adam(fresh.parameters())
            lr = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
            result = restore(root / "latest/training_state.pt", fresh, opt, lr, cfg)
            self.assertEqual(result, progress)
            self.assertEqual(len(opt.state), len(optim.state))
            self.assertEqual(lr.state_dict(), schedule.state_dict())
            for k, v in fresh.state_dict().items():
                torch.testing.assert_close(v, expected_state[k], rtol=0, atol=0)


class ActInterlockTest(unittest.TestCase):
    def test_running_act_blocks_dp_before_cuda_check(self):
        status = {task: {"state": "complete", "step": 250000, "target": 250000} for task in TASKS}
        status["16mmpeg"] = {"state": "running", "step": 249999, "target": 250000}
        with patch.object(guard, "act_status", return_value=status), patch.object(guard.subprocess, "run") as smi:
            ready, reason, _ = guard.act_gpu_gate()
            self.assertFalse(ready)
            self.assertIn("16mmpeg", reason)
            smi.assert_not_called()

    def test_post_training_process_must_release_gpu(self):
        status = {task: {"state": "complete", "step": 250000, "target": 250000} for task in TASKS}
        result = type("Output", (), {"stdout": f"11, {guard.ACT_STORE}/envs/fr3_act/bin/python\n"})
        with patch.object(guard, "act_status", return_value=status), patch.object(guard.psutil, "process_iter", return_value=[]), patch.object(guard.subprocess, "run", return_value=result):
            self.assertFalse(guard.act_gpu_gate()[0])
            result.stdout = ""
            self.assertTrue(guard.act_gpu_gate()[0])


class TemperatureTest(unittest.TestCase):
    def test_software_target_paces_solo_without_admitting_shared_mode(self):
        health = {
            "temperature": 85, "thermal_target": 84, "thermal_limit": 93,
            "throttles": ["clocks_event_reason_sw_thermal_slowdown"],
        }
        self.assertFalse(Scheduler.overheated(health))
        self.assertFalse(Scheduler.cool(health, 1))
        pace = ThermalPacing()
        pace.gpu = "fixture"
        with patch("dp_baseline.thermal.gpus", return_value={"fixture": health}), patch("dp_baseline.thermal.time.sleep") as wait:
            pace.pace(0.2)
            self.assertAlmostEqual(wait.call_args.args[0], 0.03)
        health["throttles"] = ["clocks_event_reason_hw_thermal_slowdown"]
        self.assertTrue(Scheduler.overheated(health))
