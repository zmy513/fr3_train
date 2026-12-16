"""Export split inference weights or optional ONNX graphs from a published ACT checkpoint."""
import argparse
from pathlib import Path
import shutil

import torch

from deployment.policy import ActionExport, OfflinePolicy, VisualExport, load_observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx-observation", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for filename in ("full_policy.pt", "visual_encoder.pt", "action_policy.pt", "normalization_stats.json",
                     "config.yaml", "image_preprocessing.yaml"):
        shutil.copy2(args.checkpoint / filename, args.output / filename)
    if args.onnx_observation:
        images, state = load_observation(args.onnx_observation)
        model = OfflinePolicy(args.checkpoint, split=True, precision="fp32")
        images, state = tuple(img.cuda() for img in images), state.cuda()
        with torch.no_grad():
            tokens = model.visual(*images)
        torch.onnx.export(VisualExport(model), images, args.output / "visual_encoder.onnx", dynamo=True,
                          input_names=["top", "side", "wrist_left", "wrist_right"], output_names=["camera_tokens"])
        torch.onnx.export(ActionExport(model), (tokens, state), args.output / "action_policy.onnx", dynamo=True,
                          input_names=["camera_tokens", "state"], output_names=["action"])
