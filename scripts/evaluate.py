"""Run fixed-episode offline validation for a saved Global-Local ACT checkpoint."""
import argparse
import json
from pathlib import Path

from deployment.policy import OfflinePolicy
from fr3_act.dataset import WindowDataset
from fr3_act.engine import loader, validate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    args = parser.parse_args()
    policy = OfflinePolicy(args.checkpoint, precision=args.precision)
    cfg = dict(policy.cfg, precision=args.precision)
    dataset = WindowDataset(cfg, "validation", stride=cfg["validation_stride"])
    print(json.dumps(validate(policy.full, loader(dataset, cfg), policy.norm, cfg), indent=2))
