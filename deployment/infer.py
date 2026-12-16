"""Predict a full 30x8 action chunk from a timestamp-aligned archived RGB observation."""
import argparse
from pathlib import Path

import numpy as np

from deployment.policy import OfflinePolicy, load_observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args()
    policy = OfflinePolicy(args.checkpoint, split=args.split, precision=args.precision)
    images, state = load_observation(args.observation)
    prediction = policy.predict(images, state)
    with args.output.open("xb") as stream:
        np.save(stream, prediction.cpu().numpy())
