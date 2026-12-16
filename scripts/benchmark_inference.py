"""Compare complete and split ACT inference using an archived observation."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from deployment.policy import OfflinePolicy, load_observation
from fr3_act.config import CAMERAS, atomic_json
from fr3_act.engine import autocast


@torch.inference_mode()
def benchmark(full, split, images, state, repetitions=100, warmup=15, cropped=False):
    if repetitions <= 0 or warmup < 0:
        raise ValueError("Expected positive repetitions and non-negative warmup")
    images = tuple(img.cuda() for img in images)
    state = state.cuda()
    expected = full.predict(images, state, cropped=cropped)
    actual = split.predict(images, state, cropped=cropped)
    fp16 = full.precision == "fp16"
    torch.testing.assert_close(actual, expected, atol=0.002 if fp16 else 1e-5, rtol=0.002 if fp16 else 1e-5)

    # Keep one deployed model resident for the memory measurement.
    full.full.cpu()
    torch.cuda.empty_cache()
    chunks = []
    for n in (1, 3, 5, 10):
        split.set_execution_steps(n)
        actions = torch.stack([split.next_action(images, state, cropped=cropped) for _ in range(n)], dim=1)
        torch.testing.assert_close(actions, actual[:, :n])
        assert len(split.queue) == 0
        chunks.append(n)
    normalized = split.norm.state(state)
    for _ in range(warmup):
        split.predict(images, state, cropped=cropped)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    visual, policy, overall = [], [], []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for _ in range(repetitions):
        with autocast(split.precision):
            events[0].record()
            features = split.visual(*images, cropped=cropped)
            events[1].record()
            out = split.action(features, normalized)
            split.norm.decode(out.float())
            events[2].record()
        events[2].synchronize()
        visual.append(events[0].elapsed_time(events[1]))
        policy.append(events[1].elapsed_time(events[2]))
        overall.append(events[0].elapsed_time(events[2]))
    summary = {name: {"mean": statistics.mean(sample), "p95": float(np.percentile(sample, 95))}
               for name, sample in (("visual", visual), ("action", policy), ("overall", overall))}
    return {
        "device": torch.cuda.get_device_name(), "precision": split.precision, "iterations": repetitions,
        "latency_ms": summary, "max_full_split_difference": (expected - actual).abs().max().item(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "batch_size": len(state), "run_modes_verified": chunks, "camera_order": CAMERAS,
        "includes_host_transfer": False, "models_loaded_on_gpu_during_measurement": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    images, state = load_observation(args.observation)
    full = OfflinePolicy(args.checkpoint, precision=args.precision)
    split = OfflinePolicy(args.checkpoint, split=True, precision=args.precision)
    result = benchmark(full, split, images, state, repetitions=args.iterations)
    if args.report:
        atomic_json(args.report, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
