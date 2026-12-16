"""Train, validate and resume one isolated FR3 DP experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time

import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from dp_baseline.checkpoints import pack, publish, restore, write_torch
from dp_baseline.config import STORE, TASKS, atomic_json, config, lock, now, read_json
from dp_baseline.data import TaskData, Windows
from dp_baseline.engine import Speeds, finish_training_loader, make_loader, optimizers, seed_all, update, validate
from dp_baseline.guard import require_act_gpu_release
from dp_baseline.model import FullPolicy, parameter_counts, resolved
from dp_baseline.thermal import ThermalPacing

STOP = False


def stop(_signum, _frame):
    global STOP
    STOP = True


def read_gpu_log():
    query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"]
    if gpu := os.environ.get("FR3_DP_GPU_UUID"):
        query.extend(("-i", gpu))
    try:
        row = subprocess.check_output(query, text=True, timeout=5).splitlines()[0]
        return dict(zip(("gpu_utilization", "gpu_memory", "gpu_temperature"), (float(v) for v in row.split(",")), strict=True))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


def log_metrics(writer, prefix, metrics, step):
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f"{prefix}/{name}", value, step)


def cuda_check():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CUDA with native BF16 is required for training")
    a = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    trace = (a @ a.T).trace().item()
    if trace != 1240:
        raise RuntimeError(f"CUDA numeric preflight result {trace}")
    return {"gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "bf16": True, "matrix_trace": trace}


def build(cfg, data, pretrained):
    seed_all(cfg["seed"])
    model = FullPolicy(cfg, data.stats, pretrained=pretrained, device="cuda").cuda().train()
    optimizer, schedule, clip = optimizers(model, cfg)
    return model, optimizer, schedule, clip


def status_writer(task, micro):
    p = STORE / "outputs" / task / "status.json"
    status = {
        "task": task, "gpu": os.environ.get("FR3_DP_GPU_UUID", "default"), "pid": os.getpid(),
        "target": config(task)["total_steps"], "step": 0, "micro_batch": micro,
        "command": shlex.join([sys.executable, "-u", "-m", "dp_baseline.train", *sys.argv[1:]]),
        "log": os.environ.get("FR3_DP_TRAIN_LOG"),
    }

    def record(state, **changes):
        status.update(changes, state=state, timestamp=now())
        atomic_json(p, status)

    return record


def config_for(task, data, micro):
    cfg = config(task)
    fixed = STORE / "reports" / task / "validation_windows.json"
    return resolved(dict(cfg, fingerprint=data.fingerprint, micro_batch=micro,
                         validation_fingerprint=hashlib.sha256(fixed.read_bytes()).hexdigest(),
                         accumulation=cfg["effective_batch_size"] // micro), "cuda")


def smoke(task, data, micro, record):
    from dp_baseline.inference import compare_models

    cfg = config_for(task, data, micro)
    record("smoke", step=0)
    model, optimizer, schedule, clip = build(cfg, data, pretrained=True)
    batches = cfg["smoke_steps"] * cfg["accumulation"]
    loader = make_loader(Windows(data, cfg, "train"), cfg, consumed=0, batches=batches)
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats()
    progress = {"step": 0, "consumed": 0, "last_validation": 0, "best": None}
    speed = Speeds()
    for step in range(1, cfg["smoke_steps"] + 1):
        if STOP:
            finish_training_loader(loader, iterator)
            record("paused", step=0)
            return
        loss = update(model, iterator, optimizer, schedule, clip, cfg, probe=step == 1)
        if step == 1:
            initial = loss
        elif step > 3:
            speed.append(loss)
        progress.update(step=step, consumed=step * cfg["effective_batch_size"])
        if step == 1 or step % 10 == 0:
            print(f"SMOKE task={task} step={step} mse={loss['noise_mse']:.6f}", flush=True)
    finish_training_loader(loader, iterator)
    peak_reserved = torch.cuda.max_memory_reserved()
    peak_allocated = torch.cuda.max_memory_allocated()
    validation = Windows(data, cfg, "validation")
    evaluations = validate(model, make_loader(validation, cfg, limit=8), cfg, lambda: STOP)
    if STOP:
        record("paused", step=0)
        return
    # Smoke checks use a private directory and do not create a formal checkpoint.
    with tempfile.TemporaryDirectory(dir=STORE / "tmp", prefix=f"{task}-smoke-") as directory:
        check_path = Path(directory) / "training_state.pt"
        write_torch(check_path, pack(model, optimizer, schedule, progress, cfg))
        before = torch.get_rng_state().clone()
        next_random = torch.rand(8)
        next_cuda = torch.rand(8, device="cuda")
        param = model.action.core.unet.final_conv[-1].weight
        original_weight = param.detach().clone()
        with torch.no_grad():
            param.zero_()
        assert restore(check_path, model, optimizer, schedule, cfg) == progress
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(8), next_random, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(8, device="cuda"), next_cuda, rtol=0, atol=0)
        torch.testing.assert_close(param, original_weight, rtol=0, atol=0)
        checkpoint_bytes = check_path.stat().st_size
    del iterator, optimizer, schedule
    model.zero_grad(set_to_none=True)
    batch = validation[0]
    parity = compare_models(model, batch[0][None], batch[1][None], cropped=True, iterations=8)
    metrics = {
        "task": task, "passed": True, "updates": cfg["smoke_steps"], "first": initial, "last": loss,
        "micro_batch": micro, "accumulation": cfg["accumulation"], "fingerprint": data.fingerprint,
        "validation_fingerprint": cfg["validation_fingerprint"],
        "peak_reserved_mib": peak_reserved // 2**20, "peak_allocated_mib": peak_allocated // 2**20,
        "steps_per_second": speed.read(0)["steps_per_second"], "validation_sample": evaluations,
        "parameter_counts": parameter_counts(model), "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_rng_restore": True, "inference": parity,
    }
    atomic_json(STORE / "outputs" / task / "smoke_test.json", metrics)
    report = STORE / "reports"
    with lock(STORE / "reports.lock"):
        for filename, entry in (("model_parameter_report.json", metrics["parameter_counts"]),
                                ("gpu_benchmark.json", {k: metrics[k] for k in (
                                    "micro_batch", "accumulation", "steps_per_second", "peak_reserved_mib",
                                    "peak_allocated_mib", "checkpoint_bytes", "inference")})):
            path = report / filename
            value = read_json(path) if path.is_file() else {}
            value[task] = entry
            atomic_json(path, value)
    record("smoke_passed", step=0, smoke_steps=cfg["smoke_steps"], peak_reserved_mib=metrics["peak_reserved_mib"])
    print(f"SMOKE_PASS task={task} micro={micro} peak_mib={metrics['peak_reserved_mib']}", flush=True)


def formal(task, data, micro, record):
    cfg = config_for(task, data, micro)
    path = STORE / "outputs" / task
    smoke_result = read_json(path / "smoke_test.json")
    if (not smoke_result["passed"] or smoke_result["fingerprint"] != data.fingerprint
            or smoke_result["validation_fingerprint"] != cfg["validation_fingerprint"]):
        raise ValueError("Formal training requires a passed smoke test for this frozen data contract")
    latest = path / "checkpoints/latest/training_state.pt"
    model, optimizer, schedule, clip = build(cfg, data, pretrained=not latest.is_file())
    progress = {"step": 0, "consumed": 0, "last_validation": 0, "best": None}
    if latest.is_file():
        progress = restore(latest, model, optimizer, schedule, cfg)
    cfg_path = STORE / "reports/resolved_configs" / f"{task}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (path / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    initial = progress["step"]

    def save(names):
        with lock(STORE / "checkpoint.lock"):
            publish(path / "checkpoints", names, pack(model, optimizer, schedule, progress, cfg),
                    model, cfg, data.stats, data.schema)

    batches = (cfg["total_steps"] - initial) * cfg["accumulation"]
    train_windows = make_loader(Windows(data, cfg, "train"), cfg, consumed=progress["consumed"], batches=batches)
    iterator = iter(train_windows)
    validation = make_loader(Windows(data, cfg, "validation"), cfg)
    rate = Speeds()
    pacing = ThermalPacing()
    last_status = 0.0
    record("initializing", step=initial)
    run_dir = STORE / "tensorboard/DP" / task
    print(f"FORMAL_START task={task} pid={os.getpid()} step={initial} target={cfg['total_steps']} micro={micro} "
          f"resumed={initial > 0}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    with SummaryWriter(str(run_dir), purge_step=initial + 1 if initial else None) as writer:
        while True:
            step = progress["step"]
            if STOP:
                save(["latest"])
                record("paused", step=step)
                print(f"PAUSED step={step}", flush=True)
                finish_training_loader(train_windows, iterator)
                return
            if step and step % cfg["eval_interval"] == 0 and step > progress["last_validation"]:
                record("waiting_validation", step=step)
                with lock(STORE / "validation.lock"):
                    record("validating", step=step)
                    measurement = validate(model, validation, cfg, lambda: STOP)
                    if measurement is None:
                        continue
                    progress["last_validation"] = step
                    names = ["latest"]
                    best = progress["best"]
                    if best is None or measurement["action_l1"] < best["action_l1"]:
                        progress["best"] = {"step": step, "action_l1": measurement["action_l1"]}
                        names.append("best")
                    if step % cfg["checkpoint_interval"] == 0:
                        names.append(f"step_{step:06d}")
                    if step == cfg["total_steps"]:
                        names.append("final")
                    save(names)
                    log_metrics(writer, "validation", measurement, step)
                    writer.flush()
                    print(f"VALIDATION step={step} {json.dumps(measurement)}", flush=True)
                    model.train()
            if step == cfg["total_steps"]:
                record("complete", step=step, eta_seconds=0, best=progress["best"])
                print(f"COMPLETE step={step}", flush=True)
                finish_training_loader(train_windows, iterator)
                return
            metrics = update(model, iterator, optimizer, schedule, clip, cfg)
            metrics["duration"] += pacing.pace(metrics["duration"])
            step += 1
            progress.update(step=step, consumed=progress["consumed"] + cfg["effective_batch_size"])
            rate.append(metrics)
            clock = time.monotonic()
            if step == initial + 1 or step % cfg["log_interval"] == 0 or clock - last_status >= 5:
                runtime = rate.read(cfg["total_steps"] - step)
                runtime["gpu_cooling_pause_ratio"] = pacing.pause_ratio
                memory = {"peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20}
                record("running", step=step, best=progress["best"], **runtime, **memory)
                last_status = clock
                if step == initial + 1 or step % cfg["log_interval"] == 0:
                    log_metrics(writer, "train", {k: v for k, v in metrics.items() if k not in ("duration", "data_wait")}, step)
                    performance = dict(runtime, **memory, **read_gpu_log())
                    performance["eta"] = performance["eta_seconds"]
                    log_metrics(writer, "performance", performance, step)
                    writer.flush()
                    print(f"TRAIN step={step} noise_mse={metrics['noise_mse']:.6f} "
                          f"steps_s={runtime['steps_per_second']:.2f} peak_mib={memory['peak_reserved_mib']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--micro-batch", type=int, choices=(16, 8, 4, 2, 1), default=16)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGINT, stop)
    torch.set_num_threads(2)
    record = status_writer(args.task, args.micro_batch)
    with lock(STORE / "outputs" / args.task / "worker.lock", blocking=False):
        try:
            require_act_gpu_release()
            path = STORE / "outputs" / args.task / "status.json"
            old_step = 0
            if not args.smoke_only and path.is_file():
                old = read_json(path)
                if old.get("state") in ("paused", "oom", "failed"):
                    old_step = old.get("step", 0)
            record("initializing", step=old_step)
            atomic_json(STORE / "reports/cuda_preflight.json", cuda_check())
            data = TaskData(config(args.task))
            contract = STORE / "reports" / args.task
            validated = read_json(contract / "validation_windows.json")
            if (read_json(contract / "contract.json")["fingerprint"] != data.fingerprint
                    or read_json(contract / "normalization_stats.json") != data.stats
                    or validated["seed"] != config(args.task)["seed"]
                    or validated["episode_anchor_stop"] != [list(window) for window in data.validation]):
                raise ValueError("DP dataset, statistics or validation windows differ from the audited contract")
            if args.smoke_only:
                smoke(args.task, data, args.micro_batch, record)
            else:
                formal(args.task, data, args.micro_batch, record)
        except torch.cuda.OutOfMemoryError as error:
            record("oom", reason=str(error))
            raise SystemExit(75) from error
        except Exception as error:
            record("failed", reason=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
