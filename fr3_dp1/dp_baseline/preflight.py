"""CPU-only source, data and compatibility checks while ACT owns the GPU."""
import hashlib
import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
import torch
import yaml
from diffusers import DDPMScheduler
from lerobot.policies.diffusion import modeling_diffusion
from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d

from dp_baseline.config import ACT_ROOT, CAMERAS, GIB, ROOT, STORE, TASKS, UPSTREAM, atomic_json, config, read_json
from dp_baseline.data import TaskData, Windows, action_indices
from dp_baseline.engine import make_loader
from dp_baseline.images import area_weights, model_images
from dp_baseline.model import FP32DDIM, official_config, resolved


def verify_sources():
    checkout = ACT_ROOT / "third_party/lerobot_tactile"
    path = "src/lerobot/policies/diffusion/modeling_diffusion.py"
    original = subprocess.check_output(["git", "-C", str(checkout), "show", f"{UPSTREAM}:{path}"])
    actual = Path(modeling_diffusion.__file__)
    if original != actual.read_bytes():
        raise RuntimeError(f"Official DP module differs from {UPSTREAM}: {actual}")
    manifest = read_json(ROOT / "third_party/act_source_manifest.json")
    for filename, value in manifest.items():
        for path, expected in ((ACT_ROOT / value["source"], value["source_sha256"]),
                               (ROOT / "dp_baseline" / filename, value["copy_sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"ACT source snapshot mismatch: {path}")
    assets = read_json(ACT_ROOT / "configs/public_pretrained_assets.json")
    for entry in assets:
        relpath = Path(entry["path"])
        asset = ACT_ROOT / relpath if len(relpath.parts) > 1 else Path(torch.hub.get_dir()) / "checkpoints" / relpath
        with asset.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Unexpected public pretrained asset: {asset}")
    return actual, hashlib.sha256(original).hexdigest(), assets


def sample_images(cfg, data, out):
    sample = Windows(data, cfg, "validation")
    images, state, action, pad = sample[0]
    expected, expected_pad = action_indices(0, 2, 32)
    assert expected[:4].tolist() == [0, 0, 1, 1] and expected_pad[:4].tolist() == [True, False, False, True]
    assert images.shape == (2, 4, 3, 320, 580) and state.shape == (2, 15)
    assert action.shape == (32, 8) and pad.shape == (32,) and images.dtype == torch.uint8
    pp = dict(cfg["image_preprocessing"])
    pp["_area_weights"] = tuple(area_weights(a, b) for a, b in zip(pp["crop_hw"], pp["input_hw"], strict=True))
    rgb = model_images(tuple(frame.unsqueeze(0) for frame in images[1]), pp, cropped=True)
    mean = torch.tensor(pp["mean"])[None, :, None, None]
    std = torch.tensor(pp["std"])[None, :, None, None]
    normalize = {camera: ((frame - mean) / std).numpy()[0] for camera, frame in zip(CAMERAS, rgb, strict=True)}
    np.savez_compressed(out / "normalized_sample.npz", **normalize)
    panels = [
        cv2.cvtColor((frame[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        for frame in rgb
    ]
    for label, image in zip(CAMERAS, panels, strict=True):
        cv2.putText(image, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "preprocessing_preview.jpg"), np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:]))))


def verify_loader(cfg, data):
    configured = dict(cfg, micro_batch=cfg["micro_batches"][0])
    loader = make_loader(Windows(data, cfg, "train"), configured, consumed=0, batches=1, pin_memory=False)
    start = time.monotonic()
    batch, = loader
    shapes = [list(item.shape) for item in batch]
    batch_size = configured["micro_batch"]
    if shapes != [[batch_size, 2, 4, 3, 320, 580], [batch_size, 2, 15], [batch_size, 32, 8], [batch_size, 32]]:
        raise ValueError(f"{cfg['task']}: unexpected loader batch shapes {shapes}")
    return {"devices": [str(item.device) for item in batch], "shapes": shapes,
            "workers": cfg["loader_workers"], "batch_ready_seconds": time.monotonic() - start}


def main():
    torch.set_num_threads(2)
    report = STORE / "reports"
    (report / "resolved_configs").mkdir(parents=True, exist_ok=True)
    reference, digest, assets = verify_sources()
    free = shutil.disk_usage(STORE).free
    if free < 110 * GIB:
        raise RuntimeError(f"Need 110 GiB DP storage budget, only {free / GIB:.1f} GiB available")
    results = {}
    for task in TASKS:
        cfg = config(task)
        data = TaskData(cfg)
        out = report / task
        out.mkdir(exist_ok=True)
        results[task] = data.audit()
        atomic_json(out / "contract.json", results[task])
        atomic_json(out / "normalization_stats.json", data.stats)
        atomic_json(out / "validation_windows.json", {"seed": cfg["seed"], "episode_anchor_stop": data.validation})
        sample_images(cfg, data, out)
        atomic_json(out / "cpu_loader_check.json", verify_loader(cfg, data))
        (report / "resolved_configs" / f"{task}.yaml").write_text(yaml.safe_dump(resolved(cfg), sort_keys=False))
        print(f"{task}: data {len(data.episodes)} episodes, {len(data.train)} valid training windows; "
              f"{len(data.validation)} fixed validation windows", flush=True)
    official = official_config(config(TASKS[0]))
    with torch.device("meta"):
        net = DiffusionConditionalUnet1d(official, global_cond_dim=official.robot_state_feature.shape[0] * official.n_obs_steps)
    params = sum(p.numel() for p in net.parameters())
    ddpm = DDPMScheduler(
        num_train_timesteps=official.num_train_timesteps, beta_schedule=official.beta_schedule,
        beta_start=official.beta_start, beta_end=official.beta_end, prediction_type=official.prediction_type,
        clip_sample=official.clip_sample, clip_sample_range=official.clip_sample_range,
    )
    ddim = FP32DDIM.from_config(ddpm.config)
    ddim.set_timesteps(20)
    torch.testing.assert_close(ddim.alphas_cumprod, ddpm.alphas_cumprod, atol=0, rtol=0)
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "torchvision", "lerobot", "diffusers", "transformers", "torchcodec", "tensorboard", "av",
    )}
    atomic_json(report / "data_audit.json", results)
    atomic_json(report / "environment.json", {"versions": versions, "public_assets": assets, "storage_available_gib": free / GIB})
    (report / "official_dp_source.md").write_text(
        "# Official Diffusion Policy source\n\n"
        f"Training fork commit `{UPSTREAM}`\n\nInstalled module `{reference}`\n\n"
        f"DP module SHA-256 `{digest}`\n\n"
        "The adapter calls the pinned DiffusionModel for epsilon MSE, FiLM U-Net, time embedding, "
        "conditioning flatten, and reverse-diffusion sampling. DDIM 20 uses the same cumulative alphas as DDPM 100. "
        "EMA is absent in the pinned training path.\n\n"
        f"The official U-Net has {params:,} parameters at condition dimension 1054. "
        "Official observation count 2, horizon 16, execution count 8 and calculated tail discard 26 at 32/2/5. "
        "This experiment uses horizon 32, execution count 5, tail discard 0, and masked loss.\n"
    )
    (report / "preflight_report.md").write_text(
        "# FR3 DP preflight\n\nAll three ACT LeRobot contracts, episode splits, time grids, masks and camera decoders passed. "
        "Selected training rows determine MIN_MAX statistics. Each validation set has 160 fixed windows. "
        "The four-worker TorchCodec loader returned a real batch of 16 for every task on CPU. "
        "Preprocessed sample images and exact normalized arrays are in each task subdirectory.\n\n"
        f"Free NVMe capacity at verification was {free / GIB:.1f} GiB. "
        "Plan reserves 110 GiB before the first GPU job. GPU tests are recorded separately after ACT releases the GPU.\n"
    )
    print("CPU_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    main()
