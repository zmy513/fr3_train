"""Run one real-data ACT smoke test or one independent formal training process."""
import argparse
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from yaml import safe_dump

from fr3_act.checkpoints import load_state, publish, state_for
from fr3_act.config import ROOT, STORE, TASKS, atomic_json, config
from fr3_act.dataset import WindowDataset
from fr3_act.engine import cuda_probe, loader, lock, optimizer_for, scheduler_for, seed_all, update, validate
from models.act_policy import resolved_act
from models.full_policy import FullACTPolicy, LowDimNormalization

STOP_REQUESTED = False


def on_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def model_counts(model):
    parts = {"full_policy": model, "visual_encoder": model.visual, "action_policy": model.action}
    parts.update(model.visual.encoders)
    return {key: {"total": sum(p.numel() for p in module.parameters()),
                  "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad)}
            for key, module in parts.items()}


def gpu_utilization():
    gpu = os.environ.get("FR3_ACT_GPU_UUID")
    command = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    if gpu:
        command += ["-i", gpu]
    try:
        return float(subprocess.check_output(command, text=True, timeout=3).splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def smoke_job(cfg, dataset, stats):
    seed_all(cfg["seed"])
    model = FullACTPolicy(cfg, pretrained=True).cuda().train()
    normalize = LowDimNormalization(model.action.cfg, stats, "cuda")
    opt, preset = optimizer_for(model, cfg)
    schedule = scheduler_for(opt, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "fp16")
    data = iter(loader(dataset, cfg, consumed=0))
    first = last = None
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(1, cfg["smoke_steps"] + 1):
        if STOP_REQUESTED:
            raise InterruptedError("Stopped during smoke test")
        last = update(model, opt, preset, schedule, scaler, data, normalize, cfg, check_grad=step == 1)
        if step == 1:
            first = last
        if step == 1 or step % 10 == 0:
            print(f"SMOKE step={step} loss={last['loss']:.6f} l1={last['l1']:.6f} kl={last['kl']:.6f}", flush=True)
    return {"passed": True, "optimizer_updates": cfg["smoke_steps"], "first_update": first, "last_update": last,
            "micro_batch": cfg["micro_batch"], "accumulation": cfg["effective_batch_size"] // cfg["micro_batch"],
            "dataset_fingerprint": cfg["dataset_fingerprint"], "precision": cfg["precision"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "steps_per_second": cfg["smoke_steps"] / (time.monotonic() - start),
            "parameters": model_counts(model)}


def run_smoke(cfg, dataset, stats, run_dir, override=None):
    report_path = run_dir / "smoke_test.json"
    if report_path.is_file() and override is None:
        report = json.loads(report_path.read_text())
        if (report.get("passed") and report["dataset_fingerprint"] == cfg["dataset_fingerprint"]
                and report["precision"] == cfg["precision"] and report["optimizer_updates"] == cfg["smoke_steps"]):
            return report
    candidates = [override] if override is not None else cfg["micro_batch_candidates"]
    for micro in candidates:
        cfg["micro_batch"] = micro
        try:
            result = smoke_job(cfg, dataset, stats)
        except torch.cuda.OutOfMemoryError:
            print(f"SMOKE_OOM micro_batch={micro}", flush=True)
        else:
            atomic_json(report_path, result)
            atomic_json(run_dir / "model_parameters.json", result["parameters"])
            return result
        gc.collect()
        torch.cuda.empty_cache()
    raise torch.cuda.OutOfMemoryError("All smoke micro batches exhausted")


def persist_status(path, values, **updates):
    values.update(updates, timestamp=now())
    atomic_json(path, values)


def dashboard(tensorboard, namespace, metrics, step):
    for k, v in metrics.items():
        if isinstance(v, (float, int)):
            tensorboard.add_scalar(f"{namespace}/{k}", v, step)
    for i, value in enumerate(metrics.get("errors", [])):
        name = f"joint_{i + 1}_mae" if i < 7 else "gripper_mae"
        tensorboard.add_scalar(f"{namespace}/{name}", value, step)
    for i, value in enumerate(metrics.get("lr", [])):
        tensorboard.add_scalar(f"{namespace}/lr_group_{i}", value, step)


def train(cfg, dataset, stats, smoke, run_dir, status, resume):
    seed_all(cfg["seed"])
    model = FullACTPolicy(cfg, pretrained=not resume).cuda().train()
    normalize = LowDimNormalization(model.action.cfg, stats, "cuda")
    opt, preset = optimizer_for(model, cfg)
    schedule = scheduler_for(opt, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "fp16")
    checkpoint = run_dir / "checkpoints"
    latest = checkpoint / "latest/training_state.pt"
    progress = {"step": 0, "consumed": 0, "last_validation": 0, "last_formal_checkpoint": 0, "best": None}
    if resume:
        progress = load_state(latest, model, opt, schedule, scaler, cfg)
    elif latest.is_file():
        raise FileExistsError(f"Formal state already exists. Use --resume: {latest}")
    cfg["gradient_accumulation"] = cfg["effective_batch_size"] // cfg["micro_batch"]
    cfg["act"] = resolved_act(cfg)
    (run_dir / "resolved_config.yaml").write_text(safe_dump(cfg, sort_keys=False))
    cfg["smoke_peak_bytes"] = smoke["peak_reserved_bytes"]
    output = run_dir / "status.json"
    persist_status(output, status, state="initializing", step=progress["step"], micro_batch=cfg["micro_batch"],
                   precision=cfg["precision"], smoke_peak_bytes=smoke["peak_reserved_bytes"])
    training = iter(loader(dataset, cfg, consumed=progress["consumed"]))
    val = WindowDataset(cfg, "validation", artifact_dir=dataset.folder, stride=cfg["validation_stride"])
    validation = loader(val, cfg)
    start = time.monotonic()
    initial = progress["step"]
    recent, last_step_time, step_time = [], start, start
    last_val_end = start
    last_status = start
    torch.cuda.reset_peak_memory_stats()
    print(f"FORMAL_START task={cfg['task']} step={initial} pid={os.getpid()} "
          f"micro_batch={cfg['micro_batch']} precision={cfg['precision']} target={cfg['total_steps']}", flush=True)
    tensorboard = SummaryWriter(str(run_dir / "tensorboard"), purge_step=initial + 1 if resume else None)
    tensorboard.add_text("model", "Global-Local ACT", initial)
    with tensorboard:
        while progress["step"] <= cfg["total_steps"]:
            step = progress["step"]
            if STOP_REQUESTED:
                with lock(STORE / "validation_and_checkpoint.lock"):
                    publish(checkpoint, "latest", state_for(model, opt, schedule, scaler, progress, cfg),
                            model, cfg, stats, deployment=False)
                persist_status(output, status, state="paused", step=step)
                print(f"PAUSED step={step}", flush=True)
                return
            if step and step % cfg["eval_interval"] == 0 and step > progress["last_validation"]:
                with lock(STORE / "validation_and_checkpoint.lock"):
                    persist_status(output, status, state="validating", step=step)
                    measured = validate(model, validation, normalize, cfg)
                    progress["last_validation"] = step
                    best = progress["best"]
                    if best is None or measured["prior_normalized_l1"] < best["metric"]:
                        progress["best"] = {"metric": measured["prior_normalized_l1"], "step": step}
                        publish(checkpoint, "best", state_for(model, opt, schedule, scaler, progress, cfg),
                                model, cfg, stats, deployment=True)
                    if step % cfg["checkpoint_interval"] == 0 and step > progress["last_formal_checkpoint"]:
                        progress["last_formal_checkpoint"] = step
                        publish(checkpoint, f"step_{step:06d}", state_for(model, opt, schedule, scaler, progress, cfg),
                                model, cfg, stats, deployment=True)
                    publish(checkpoint, "latest", state_for(model, opt, schedule, scaler, progress, cfg),
                            model, cfg, stats, deployment=False)
                    dashboard(tensorboard, "validation", measured, step)
                    print(f"VALIDATION step={step} {json.dumps(measured)}", flush=True)
                    tensorboard.flush()
                    model.train()
                last_val_end = time.monotonic()
                last_step_time = last_val_end
            if step == cfg["total_steps"]:
                persist_status(output, status, state="complete", step=step, best=progress["best"], eta_seconds=0)
                print(f"COMPLETE step={step}", flush=True)
                return
            metrics = update(model, opt, preset, schedule, scaler, training, normalize, cfg)
            step_time = time.monotonic()
            recent.append((step_time - last_step_time, metrics["loading_seconds"]))
            last_step_time = step_time
            recent = recent[-100:]
            progress["step"] += 1
            progress["consumed"] += cfg["effective_batch_size"]
            step = progress["step"]
            if step == initial + 1 or step % cfg["log_interval"] == 0 or step_time - last_status >= 5:
                wall = sum(period for period, _ in recent)
                data_wait = sum(wait for _, wait in recent)
                rate = len(recent) / wall if wall > 0 else 0.0
                used = torch.cuda.max_memory_reserved()
                eta = (cfg["total_steps"] - step) / rate if rate > 0 else None
                persist_status(output, status, state="running", step=step, best=progress["best"],
                               steps_per_second=rate, data_wait_fraction=data_wait / max(wall, 1e-9),
                               peak_reserved_bytes=used, eta_seconds=eta,
                               last_validation_seconds_ago=step_time - last_val_end)
                last_status = step_time
                if step == initial + 1 or step % cfg["log_interval"] == 0:
                    metrics.update(steps_per_second=rate, eta_seconds=eta, peak_reserved_mib=used / 2**20,
                                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                   gpu_utilization=gpu_utilization(), data_wait_fraction=data_wait / max(wall, 1e-9))
                    dashboard(tensorboard, "train", metrics, step)
                    tensorboard.flush()
                    print(f"TRAIN step={step} loss={metrics['loss']:.6f} l1={metrics['l1']:.6f} "
                          f"kl={metrics['kl']:.6f} steps_s={rate:.3f} memory_mib={used / 2**20:.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--micro-batch", type=int, choices=[16, 8, 4, 2, 1])
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, on_stop)
    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    cfg = config(args.task)
    torch.set_num_threads(2)
    artifact_dir = ROOT / "datasets" / args.task
    run_dir = ROOT / "outputs" / args.task
    run_dir.mkdir(exist_ok=True)
    status_path = run_dir / "status.json"
    status = {"task": args.task, "pid": os.getpid(), "target": cfg["total_steps"], "step": 0,
              "command": shlex.join([sys.executable, "-m", "scripts.train", *sys.argv[1:]]),
              "gpu": os.environ.get("FR3_ACT_GPU_UUID", "default"),
              "gpu_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all")}
    if args.resume and status_path.is_file():
        old = json.loads(status_path.read_text())
        status["step"] = old.get("step", 0)
    status["log"] = os.environ.get("FR3_ACT_TRAIN_LOG")
    with lock(run_dir / "run.lock", blocking=False):
        try:
            probe = cuda_probe()
            atomic_json(run_dir / "cuda_preflight.json", probe)
            cfg["precision"] = probe["precision"]
            conversion = json.loads((artifact_dir / "conversion_report.json").read_text())
            cfg["dataset_fingerprint"] = conversion["dataset_fingerprint"]
            actual_fingerprint = hashlib.sha256((artifact_dir / "dataset_report.json").read_bytes()).hexdigest()
            if actual_fingerprint != cfg["dataset_fingerprint"]:
                raise ValueError("Converted dataset differs from the current audit")
            dataset = WindowDataset(cfg, "train")
            stats = json.loads((artifact_dir / "normalization_stats.json").read_text())
            persist_status(status_path, status, state="smoke" if args.smoke_only or not args.resume else "initializing")
            if args.resume:
                smoke = json.loads((run_dir / "smoke_test.json").read_text())
                if not smoke.get("passed") or smoke["dataset_fingerprint"] != cfg["dataset_fingerprint"]:
                    raise ValueError("No passed smoke test for this dataset")
            else:
                smoke = run_smoke(cfg, dataset, stats, run_dir, args.micro_batch)
            cfg["micro_batch"] = args.micro_batch or smoke["micro_batch"]
            if args.smoke_only:
                persist_status(status_path, status, state="smoke_passed", micro_batch=cfg["micro_batch"])
                return
            gc.collect()
            torch.cuda.empty_cache()
            train(cfg, dataset, stats, smoke, run_dir, status, args.resume)
        except InterruptedError:
            persist_status(status_path, status, state="paused")
        except torch.cuda.OutOfMemoryError as exc:
            persist_status(status_path, status, state="oom", error=str(exc))
            print(f"OOM {exc}", flush=True)
            raise SystemExit(75) from exc
        except BaseException as exc:
            persist_status(status_path, status, state="failed", error=f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
