"""Export same-step deployment bundles and optional ONNX graph components."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

import torch

from dp_baseline.checkpoints import deployment_files
from dp_baseline.config import read_json
from dp_baseline.inference import DenoiseExport, OfflinePolicy, VisualExport
from dp_baseline.model import FullPolicy


def export(checkpoint, destination, onnx=False):
    checkpoint = Path(checkpoint).resolve(strict=True)
    destination = Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(destination)
    saved = torch.load(checkpoint / "training_state.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg = saved["config"]
    bundle = read_json(checkpoint / "bundle.json")
    if bundle["task"] != cfg["task"] or bundle["step"] != saved["global_step"]:
        raise ValueError("Checkpoint metadata disagrees with the saved training state")
    stats = read_json(checkpoint / "normalization_stats.json")
    schema = read_json(checkpoint / "feature_schema.json")
    weight_bytes = sum(value.numel() * value.element_size() for value in saved["model"].values())
    if shutil.disk_usage(destination.parent).free < weight_bytes * (3.3 if onnx else 2.2):
        raise OSError(f"Insufficient space for deployment bundle in {destination.parent}")
    model = FullPolicy(cfg, stats).eval()
    model.load_state_dict(saved["model"])
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".dp-export-") as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        deployment_files(staging, cfg, stats, schema, model, saved["global_step"])
        if onnx:
            policy = OfflinePolicy(staging, mode="split", device="cpu", precision="fp32")
            raw_hw = cfg["image_preprocessing"]["raw_hw"]
            four = tuple(torch.zeros((1, *raw_hw, 3), dtype=torch.uint8) for _ in range(4))
            torch.onnx.export(VisualExport(policy.visual), four, staging / "visual_encoder.onnx", dynamo=True,
                              input_names=["top", "side", "wrist_left", "wrist_right"], output_names=["features"])
            inputs = (
                torch.zeros(1, cfg["n_obs_steps"], 4, cfg["camera_feature_dim"]),
                torch.zeros(1, cfg["n_obs_steps"], cfg["state_dim"]),
                torch.zeros(1, cfg["horizon"], cfg["action_dim"]), torch.zeros(1, dtype=torch.int64),
            )
            torch.onnx.export(DenoiseExport(policy.action), inputs, staging / "denoise.onnx", dynamo=True,
                              input_names=["features", "state", "noisy_action", "timestep"], output_names=["epsilon"])
        os.rename(staging, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.destination, args.onnx)
