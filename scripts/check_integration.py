"""Exercise the data, CUDA, checkpoint and deployment interfaces on two real episode clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch

from deployment.policy import OfflinePolicy
from fr3_act.audit import RGB, lowdim, metadata
from fr3_act.checkpoints import atomic_torch, load_state, publish, state_for
from fr3_act.config import CAMERAS, STORE, atomic_json, config
from fr3_act.conversion import encode_video, features, save_staged
from fr3_act.dataset import FixedBatchSampler, WindowDataset, valid_window_lengths
from fr3_act.engine import cuda_probe, loader, optimizer_for, scheduler_for, seed_all, update, validate
from fr3_act.images import crop_rgb
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from models.full_policy import FullACTPolicy, LowDimNormalization
from scripts.benchmark_inference import benchmark
from scripts import train as trainer


def setup_fixture(cfg, base, paths, n=48):
    writer = LeRobotDataset.create(repo_id=f"fr3-local/{cfg['task']}", root=base / "lerobot", fps=30,
                                   features=features(cfg), robot_type="fr3", vcodec="h264")
    rows, stock, reports, raw = [], None, [], None
    for ep, raw_path in enumerate(paths):
        folder = base / f"episode{ep}"
        folder.mkdir()
        _, meta = metadata(raw_path)
        with h5py.File(raw_path, "r") as source:
            top, side, wrist = [source[key][:n] for key in RGB]
            state, action = lowdim(source)
        images = (top, side, wrist[:, 0], wrist[:, 1])
        if ep == 0:
            stock = {"observation.state": state[:n], "action": action[:n]}
            raw = tuple(torch.from_numpy(np.array(img[:1], copy=True)) for img in images), torch.from_numpy(state[:1]).float()
        prep = cfg["image_preprocessing"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            codecs = {cam: pool.submit(encode_video, folder / f"{cam}.mp4",
                                       np.stack([crop_rgb(f, cam, prep) for f in array]), 30, cfg["video"])
                      for cam, array in zip(CAMERAS, images, strict=True)}
            reports.append({cam: job.result() for cam, job in codecs.items()})
        np.savez(folder / "frames.npz", state=state[:n].astype(np.float32), action=action[:n].astype(np.float32),
                 timestamp=np.arange(n) / 30)
        save_staged(writer, folder, cfg["task"], 30)
        rows.append({"episode_index": ep, "split": "train" if ep == 0 else "validation", "frames": n,
                     "invalid_rows": [5], "original": str(raw_path), "source_frames": meta["frames"]})
    writer.finalize()
    atomic_json(base / "dataset_report.json", {"episodes": rows})
    stats = {key: {"mean": array[np.arange(n) != 5].mean(axis=0).tolist(),
                   "std": array[np.arange(n) != 5].std(axis=0).tolist()} for key, array in stock.items()}
    return stats, reports, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs=2, type=Path)
    parser.add_argument("--smoke-updates", type=int, default=100)
    parser.add_argument("--check-lifecycle", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    probe = cuda_probe()
    cfg = config("16mmbar")
    cfg.update(dataset_fingerprint="integration_fixture_on_real_frames", precision=probe["precision"],
               smoke_steps=args.smoke_updates)
    with tempfile.TemporaryDirectory(dir=STORE / "tmp", prefix="integration-") as temp:
        folder = Path(temp)
        stats, codec, raw = setup_fixture(cfg, folder, args.episodes)
        ds = WindowDataset(cfg, "train", artifact_dir=folder)
        val = WindowDataset(cfg, "validation", artifact_dir=folder, stride=5)
        assert valid_window_lengths(8, [5], 30).tolist() == [5, 4, 3, 2, 1, 0, 2, 1]
        assert ds[0][3].tolist() == [False] * 5 + [True] * 25
        assert ds[-1][3].tolist() == [False] + [True] * 29
        ordering = FixedBatchSampler(len(ds), 16, cfg["seed"])
        sequence = iter(ordering)
        next(sequence)
        assert next(sequence) == next(iter(FixedBatchSampler(len(ds), 16, cfg["seed"], 16)))
        smoke = trainer.run_smoke(cfg, ds, stats, folder, 16)
        gc.collect()
        torch.cuda.empty_cache()
        seed_all(cfg["seed"])
        model = FullACTPolicy(cfg, pretrained=True).cuda().train()
        norm = LowDimNormalization(model.action.cfg, stats, "cuda")
        optimizer, preset = optimizer_for(model, cfg)
        schedule = scheduler_for(optimizer, cfg)
        amp = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "fp16")
        training_batch = iter(loader(ds, cfg, consumed=0))
        update(model, optimizer, preset, schedule, amp, training_batch, norm, cfg)
        package = folder / "state.pt"
        checkpoint = state_for(model, optimizer, schedule, amp, {"step": 1, "consumed": 16}, cfg)
        atomic_torch(package, checkpoint)
        original_next = update(model, optimizer, preset, schedule, amp, training_batch, norm, cfg)
        loaded = load_state(package, model, optimizer, schedule, amp, cfg)
        assert loaded == {"step": 1, "consumed": 16}
        resumed_batch = iter(loader(ds, cfg, consumed=loaded["consumed"]))
        resumed = update(model, optimizer, preset, schedule, amp, resumed_batch, norm, cfg)
        np.testing.assert_allclose(resumed["loss"], original_next["loss"], rtol=1e-4, atol=1e-5)
        metrics = validate(model, loader(val, cfg), norm, cfg)
        publish(folder / "checkpoints", "integration", state_for(model, optimizer, schedule, amp,
                {"step": 2, "consumed": 32}, cfg), model, cfg, stats, deployment=True)
        del model, optimizer, schedule, training_batch, resumed_batch, checkpoint
        gc.collect()
        torch.cuda.empty_cache()
        path = folder / "checkpoints/integration"
        complete = OfflinePolicy(path, precision="fp16")
        split = OfflinePolicy(path, split=True, precision="fp16")
        measured = benchmark(complete, split, *raw, repetitions=20, warmup=5)
        result = {"cuda": probe, "source_clips": [str(path) for path in args.episodes], "video": codec,
                  "lerobot_samples": {"train": len(ds), "validation": len(val)}, "smoke": smoke,
                  "resume": {"original": original_next["loss"], "restored": resumed["loss"]},
                  "validation": metrics, "inference": measured}
        if args.check_lifecycle:
            lifecycle = folder / "lifecycle"
            lifecycle.mkdir()
            short = dict(cfg, total_steps=4, warmup_steps=2, eval_interval=2, checkpoint_interval=4,
                         loader_workers=0, validation_stride=5)
            trainer.STOP_REQUESTED = True
            try:
                trainer.train(short, ds, stats, smoke, lifecycle, {}, resume=False)
            finally:
                trainer.STOP_REQUESTED = False
            pause = json.loads((lifecycle / "status.json").read_text())
            assert pause["state"] == "paused" and pause["step"] == 0
            trainer.train(short, ds, stats, smoke, lifecycle, {}, resume=True)
            completed = json.loads((lifecycle / "status.json").read_text())
            assert completed["state"] == "complete" and completed["step"] == 4
            ckpt = lifecycle / "checkpoints"
            assert all((ckpt / name / "training_state.pt").is_file() for name in ("latest", "best", "step_000004"))
            result["lifecycle"] = {"paused": pause, "complete": completed}
        target = "integration_test.json" if args.smoke_updates == 100 else "integration_lifecycle.json"
        atomic_json(STORE / "logs" / target, result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
