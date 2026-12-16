"""Run independent CUDA training processes using measured scheduling decisions."""
import argparse
from collections import defaultdict, deque
from datetime import datetime
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import psutil

from fr3_act.config import ROOT, STORE, TASKS, atomic_json, config
from fr3_act.engine import lock

STOP = False
TOTAL_STEPS = 250000
RUNNING = ("running", "validating", "initializing", "smoke")


def stop(signum, frame):
    global STOP
    STOP = True


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def gpu_samples():
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=15)
    result = {}
    for device in ET.fromstring(xml).findall("gpu"):
        def numeric(tag):
            item = (device.findtext(tag) or "").split()
            return int(item[0]) if item and item[0].lstrip("-").isdigit() else None

        uuid = device.findtext("uuid")
        total = numeric("fb_memory_usage/total")
        used = numeric("fb_memory_usage/used")
        temp = numeric("temperature/gpu_temp")
        thermal_limit = numeric("temperature/gpu_temp_max_gpu_threshold")
        if not uuid or total is None or used is None:
            continue
        result[uuid] = {
            "index": numeric("minor_number"), "uuid": uuid, "name": device.findtext("product_name"),
            "total_mib": total, "used_mib": used, "free_mib": total - used,
            "utilization": numeric("utilization/gpu_util") or 0, "temperature": temp,
            "thermal_headroom": thermal_limit - temp if temp is not None and thermal_limit is not None else None,
        }
    return result


def prepare_state(task):
    root = ROOT / "datasets" / task
    if (root / "lerobot/meta/info.json").is_file() and (root / "conversion_report.json").is_file():
        return "ready"
    status = read_json(ROOT / "logs" / task / "prepare_status.json")
    return status.get("state", "waiting_for_data")


def measure(window, seconds):
    if len(window) < 2 or window[-1]["monotonic"] - window[0]["monotonic"] < seconds:
        return None
    elapsed = window[-1]["monotonic"] - window[0]["monotonic"]
    updates = window[-1]["step"] - window[0]["step"]
    return updates / elapsed if updates > 0 else None


def completion_time(remaining, active, rates, solo):
    """Estimate the current group, then release occupied GPUs and run pending tasks."""
    work = dict(remaining)
    by_gpu = defaultdict(list)
    for task, gpu in active.items():
        by_gpu[gpu].append(task)
    lane_time = {}
    for gpu, jobs in by_gpu.items():
        elapsed = 0.0
        while jobs:
            speed = {task: (rates.get(task, solo[task]) if len(jobs) > 1 else solo[task]) for task in jobs}
            tick = min(work[task] / speed[task] for task in jobs)
            elapsed += tick
            for task in jobs:
                work[task] = max(0.0, work[task] - speed[task] * tick)
            jobs = [task for task in jobs if work[task] > 1e-5]
        lane_time[gpu] = elapsed
    if not lane_time:
        lane_time["unassigned"] = 0.0
    for task in TASKS:
        if task in work and task not in active:
            gpu = min(lane_time, key=lane_time.__getitem__)
            lane_time[gpu] += work[task] / solo[task]
    return max(lane_time.values(), default=0)


class Scheduler:
    def __init__(self, interval, baseline):
        self.log = STORE / "logs"
        self.policy = config(TASKS[0])["scheduler_gpu"]
        self.interval = interval or self.policy["sample_seconds"]
        self.baseline = baseline or self.policy["baseline_seconds"]
        self.jobs = {}
        self.windows = defaultdict(lambda: deque(maxlen=max(8, int(self.baseline / self.interval) + 5)))
        self.gpu_windows = defaultdict(lambda: deque(maxlen=max(8, int(self.baseline / self.interval) + 5)))
        self.solo = {}
        self.baselines_reported = set()
        self.failed = {}
        self.recovery = {}
        self.avoided = set()
        self.first_training = False
        self.trial = None
        self.mode = None
        self.previous_disk = None
        self.previous_at = None

    def event(self, action, **values):
        record = {"time": timestamp(), "event": action, **values}
        with (self.log / "scheduler.jsonl").open("a") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if action != "sample":
            print(json.dumps(record, ensure_ascii=False), flush=True)

    def status(self, task):
        return read_json(ROOT / "outputs" / task / "status.json")

    def history_sample(self, gpus):
        moment = time.monotonic()
        memory = psutil.virtual_memory()
        disk = psutil.disk_io_counters(perdisk=True)
        speeds = {}
        if self.previous_disk is not None:
            duration = moment - self.previous_at
            for name, current in disk.items():
                if not name.startswith(("sd", "nvme")) or name not in self.previous_disk:
                    continue
                previous = self.previous_disk[name]
                speeds[name] = {"read_mib_s": (current.read_bytes - previous.read_bytes) / duration / 2**20,
                                "write_mib_s": (current.write_bytes - previous.write_bytes) / duration / 2**20,
                                "busy_fraction": (current.busy_time - previous.busy_time) / duration / 1000}
        self.previous_disk, self.previous_at = disk, moment
        host = {"cpu_percent": psutil.cpu_percent(), "available_memory": memory.available, "memory": memory.total,
                "disks": speeds}
        for uuid, gpu in gpus.items():
            self.gpu_windows[uuid].append(dict(gpu, monotonic=moment))
        states = {}
        for task in TASKS:
            state = self.status(task)
            prep = prepare_state(task)
            if task in self.jobs:
                job = self.jobs[task]
                if state.get("pid") != job["process"].pid:
                    state = {"state": "launching", "step": state.get("step", 0), "pid": job["process"].pid,
                             "gpu": job["gpu"], "log": str(job["log"])}
                if state.get("state") == "running" and job["stopping"] is None:
                    self.windows[task].append(dict(state, monotonic=moment))
                    if task == TASKS[0] and state.get("step", 0) > 0:
                        self.first_training = True
            else:
                # A fresh scheduler must not seize or signal a preexisting/manual worker.
                pid = state.get("pid")
                if state.get("state") in RUNNING and pid and psutil.pid_exists(pid):
                    state = dict(state, external=True)
                elif state.get("state") != "complete":
                    state = dict(state, state="failed" if task in self.failed else (
                        "paused" if state.get("state") == "paused" else "waiting"))
            states[task] = dict(state, preparation=prep, scheduler_error=self.failed.get(task))
        snapshot = {"time": timestamp(), "pid": os.getpid(), "gpus": gpus, "host": host, "tasks": states,
                    "mode": self.mode, "trial": self.trial, "measured_solo_rates": dict(self.solo)}
        atomic_json(self.log / "scheduler_status.json", snapshot)
        self.event("sample", snapshot=snapshot)
        return states, host

    def launch(self, task, gpu, *, trial=False, formal=False):
        old = self.status(task)
        checkpoint = ROOT / "outputs" / task / "checkpoints/latest/training_state.pt"
        command = [sys.executable, "-u", "-m", "scripts.train", task]
        smoke = read_json(ROOT / "outputs" / task / "smoke_test.json")
        conversion = read_json(ROOT / "datasets" / task / "conversion_report.json")
        smoke_ok = (smoke.get("passed") and smoke.get("optimizer_updates") == config(task)["smoke_steps"]
                    and smoke.get("dataset_fingerprint") == conversion.get("dataset_fingerprint"))
        stage = "formal" if formal or smoke_ok or checkpoint.is_file() else "smoke"
        if stage == "smoke":
            command.append("--smoke-only")
        if checkpoint.is_file():
            command.append("--resume")
        if task in self.recovery:
            command.extend(("--micro-batch", str(self.recovery[task])))
        elif checkpoint.is_file() and old.get("micro_batch"):
            command.extend(("--micro-batch", str(old["micro_batch"])))
        log = (ROOT / "logs" / task / "train.log").resolve()
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FR3_ACT_GPU_UUID=gpu,
                           FR3_ACT_TRAIN_LOG=str(log), PYTHONUNBUFFERED="1", TMPDIR="/tmp")
        with log.open("a") as output:
            process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=environment)
        self.jobs[task] = {"process": process, "gpu": gpu, "started": time.monotonic(), "log": log,
                           "stopping": None, "stage": stage}
        self.windows[task].clear()
        self.gpu_windows[gpu].clear()
        self.event("launch", task=task, gpu=gpu, pid=process.pid, command=command, log=str(log),
                   resume=checkpoint.is_file(), trial=trial, stage=stage)

    def pause(self, task, reason):
        job = self.jobs[task]
        if job["stopping"] is None and job["process"].poll() is None:
            job["stopping"] = reason
            if self.status(task).get("pid") == job["process"].pid:
                job["process"].send_signal(signal.SIGUSR1)
                job["signalled"] = True
            self.event("pause_requested", task=task, reason=reason, pid=job["process"].pid)

    def reap(self):
        for task, job in list(self.jobs.items()):
            exit_code = job["process"].poll()
            if exit_code is None:
                if job["stopping"] and not job.get("signalled") and self.status(task).get("pid") == job["process"].pid:
                    job["process"].send_signal(signal.SIGUSR1)
                    job["signalled"] = True
                continue
            del self.jobs[task]
            status = self.status(task)
            self.event("exit", task=task, return_code=exit_code, state=status.get("state"), step=status.get("step"),
                       reason=job["stopping"])
            if (exit_code == 0 and job["stage"] == "smoke" and status.get("state") == "smoke_passed"
                    and not job["stopping"] and not STOP):
                self.launch(task, job["gpu"], trial=bool(self.trial and self.trial["candidate"] == task), formal=True)
                continue
            if exit_code == 75:
                micro = status.get("micro_batch", 16)
                if micro > 1:
                    self.recovery[task] = micro // 2
                else:
                    self.failed[task] = "CUDA OOM at minimum micro batch"
                existing = tuple(name for name, peer in self.jobs.items() if peer["gpu"] == job["gpu"])
                if existing:
                    self.avoided.add((task, job["gpu"], existing))
            elif exit_code != 0:
                self.failed[task] = status.get("error", f"Training exited with code {exit_code}")
            if self.trial and self.trial["candidate"] == task:
                self.trial = None

    def transition(self):
        current = tuple((task, job["gpu"]) for task, job in self.jobs.items() if job["stopping"] is None)
        if current == self.mode:
            return
        self.mode = current
        for window in self.windows.values():
            window.clear()
        for window in self.gpu_windows.values():
            window.clear()
        self.event("mode", assignments=current)

    def trial_result(self, states, gpus, host):
        trial = self.trial
        task, gpu = trial["candidate"], trial["gpu"]
        peers = trial["peers"]
        if task not in self.jobs:
            self.trial = None
            return
        if not all(name in self.jobs for name in peers):
            self.event("trial_accepted", task=task, reason="incumbent finished during trial")
            self.trial = None
            return
        group = (*peers, task)
        if any(self.jobs[name]["stopping"] for name in group):
            return
        rates = {name: measure(self.windows[name], self.baseline) for name in group}
        if any(rate is None for rate in rates.values()):
            return
        for name in group:
            self.solo.setdefault(name, rates[name])
        remainder = {name: max(0, TOTAL_STEPS - states[name].get("step", 0))
                     for name in TASKS if states[name].get("state") != "complete"}
        # Comparable solo speeds come from an earlier solo run or the task's isolated smoke.
        known = dict(self.solo)
        baseline_rate = statistics.median(known.values())
        for name in remainder:
            smoke = read_json(ROOT / "outputs" / name / "smoke_test.json")
            known.setdefault(name, smoke.get("steps_per_second") or baseline_rate)
        smoke = read_json(ROOT / "outputs" / task / "smoke_test.json")
        if task not in trial["previously_solo"] and smoke.get("steps_per_second"):
            known[task] = max(rates[task], smoke["steps_per_second"])
        assignments = {name: job["gpu"] for name, job in self.jobs.items()}
        serial = completion_time(remainder, {name: dev for name, dev in assignments.items() if name != task},
                                 trial["prior_rates"], known)
        concurrent = completion_time(remainder, assignments, rates, known)
        peak = max(sample["used_mib"] for sample in self.gpu_windows[gpu])
        record = {"task": task, "gpu": gpu, "measured_rates": rates, "baseline_rates": known,
                  "gpu_peak_mib": peak, "aggregate_steps_s": sum(rates.values()),
                  "serial_eta_seconds": serial, "shared_eta_seconds": concurrent}
        if concurrent < serial and peak <= gpus[gpu]["total_mib"] * self.policy["max_memory_fraction"]:
            self.event("trial_accepted", **record)
        else:
            self.avoided.add((task, gpu, tuple(peers)))
            self.pause(task, "concurrent makespan or peak memory rejected")
            self.event("trial_rejected", **record)
        self.trial = None

    def cycle(self, gpus):
        self.reap()
        self.transition()
        states, host = self.history_sample(gpus)
        if STOP:
            for task in self.jobs:
                self.pause(task, "scheduler shutdown")
            return not self.jobs
        if not gpus:
            self.event("waiting_for_gpu")
            return False
        if all(states[name].get("state") == "complete" for name in TASKS):
            self.event("all_complete")
            return True
        for gpu, health in gpus.items():
            occupants = [task for task, job in self.jobs.items() if job["gpu"] == gpu]
            if not occupants:
                continue
            pressure = (health["used_mib"] > health["total_mib"] * self.policy["max_memory_fraction"] or
                        host["available_memory"] < host["memory"] * self.policy["min_host_available_fraction"] or
                        (health["thermal_headroom"] is not None and health["thermal_headroom"] <= 5))
            critical_temperature = health["thermal_headroom"] is not None and health["thermal_headroom"] <= 0
            critical_host_memory = host["available_memory"] < 2 * 2**30
            if pressure and (len(occupants) > 1 or critical_temperature or critical_host_memory):
                task = occupants[-1]
                self.avoided.add((task, gpu, tuple(occupants[:-1])))
                self.pause(task, "GPU memory, temperature, or host memory pressure")
                if self.trial and self.trial["candidate"] == task:
                    self.trial = None
        if self.trial:
            self.trial_result(states, gpus, host)
            return False
        if any(job["stopping"] for job in self.jobs.values()):
            return False
        external_gpus = {state.get("gpu") for state in states.values() if state.get("external")}
        occupied = defaultdict(list)
        for name, job in self.jobs.items():
            occupied[job["gpu"]].append(name)
        for uuid, group in occupied.items():
            if len(group) == 1:
                measured = measure(self.windows[group[0]], self.baseline)
                if measured:
                    name = group[0]
                    self.solo[name] = measured
                    key = (name, self.jobs[name]["process"].pid)
                    samples = self.gpu_windows[uuid]
                    if key not in self.baselines_reported and samples:
                        self.baselines_reported.add(key)
                        self.event("solo_baseline", task=name, gpu=uuid, steps_s=measured,
                                   window_seconds=self.windows[name][-1]["monotonic"] - self.windows[name][0]["monotonic"],
                                   utilization_median=statistics.median(s["utilization"] for s in samples),
                                   peak_used_mib=max(s["used_mib"] for s in samples),
                                   free_memory_low_mib=min(s["free_mib"] for s in samples),
                                   temperature_max=max(s["temperature"] or 0 for s in samples),
                                   data_wait_fraction=states[name].get("data_wait_fraction"), host_snapshot=host)
        for gpu, group in occupied.items():
            if len(group) > 1:
                rates = {name: measure(self.windows[name], self.baseline) for name in group}
                if all(rates.values()) and all(name in self.solo for name in group):
                    remaining = {name: max(0, TOTAL_STEPS - states[name].get("step", 0)) for name in group}
                    assignments = {name: gpu for name in group}
                    shared = completion_time(remaining, assignments, rates, self.solo)
                    baseline = sum(remaining[name] / self.solo[name] for name in group)
                    stalled_io = any(s.get("busy_fraction", 0) > 0.95 for s in host["disks"].values())
                    if shared > 1.05 * baseline or (shared >= baseline and stalled_io):
                        task = group[-1]
                        self.avoided.add((task, gpu, tuple(group[:-1])))
                        self.pause(task, "sustained shared throughput regression")
                        return False
        waiting = [name for name in TASKS if name not in self.jobs and not states[name].get("external")
                   and states[name].get("state") not in ("complete", "failed")]
        if not waiting:
            return not self.jobs and not any(states[name].get("external") for name in TASKS)
        candidate = waiting[0]
        if states[candidate]["preparation"] != "ready":
            return False
        if candidate != TASKS[0] and not (self.first_training or states[TASKS[0]].get("state") == "complete"):
            return False
        if TASKS[0] in self.jobs and not measure(self.windows[TASKS[0]], self.baseline) and len(occupied) == 1:
            return False
        free = [gpu for gpu in gpus if gpu not in occupied and gpu not in external_gpus
                and gpus[gpu]["utilization"] < self.policy["share_consider_utilization"]
                and gpus[gpu]["free_mib"] >= 4096
                and (gpus[gpu]["thermal_headroom"] is None or gpus[gpu]["thermal_headroom"] > 5)
                and host["available_memory"] >= host["memory"] * self.policy["min_host_available_fraction"]]
        if free:
            self.launch(candidate, max(free, key=lambda gpu: gpus[gpu]["free_mib"]))
            return False
        for gpu, peers in occupied.items():
            if gpu in external_gpus or (candidate, gpu, tuple(peers)) in self.avoided:
                continue
            samples = self.gpu_windows[gpu]
            if len(samples) < 2 or samples[-1]["monotonic"] - samples[0]["monotonic"] < self.baseline:
                continue
            prior = {name: measure(self.windows[name], self.baseline) for name in peers}
            if not all(prior.values()):
                continue
            utilization = statistics.median(s["utilization"] for s in samples)
            mature_solo = [states[name].get("peak_reserved_bytes", 0) / 2**20 for name in peers]
            check = read_json(ROOT / "outputs" / candidate / "smoke_test.json")
            expected = check.get("peak_reserved_bytes", 0) / 2**20 or max(mature_solo)
            peak = max(s["used_mib"] for s in samples)
            if (utilization >= self.policy["share_consider_utilization"] or
                    peak + expected > gpus[gpu]["total_mib"] * self.policy["max_memory_fraction"] or
                    host["available_memory"] < host["memory"] * self.policy["min_host_available_fraction"]):
                continue
            self.trial = {"candidate": candidate, "gpu": gpu, "peers": peers, "prior_rates": prior,
                          "previously_solo": sorted(self.solo)}
            self.launch(candidate, gpu, trial=True)
            return False
        return False

    def run(self):
        self.event("start", pid=os.getpid(), baseline_seconds=self.baseline)
        while True:
            try:
                gpus = gpu_samples()
            except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as error:
                self.event("gpu_probe_failed", error=str(error))
                gpus = {}
            if self.cycle(gpus):
                return
            time.sleep(self.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-seconds", type=float)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with lock(STORE / "scheduler.lock", blocking=False):
        Scheduler(args.sample_seconds, None).run()


if __name__ == "__main__":
    main()
