"""DP-owned scheduling and measured concurrency, with an exclusive ACT guard."""
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import psutil

from dp_baseline.config import GIB, ROOT, STORE, TASKS, atomic_json, lock, now, read_json
from dp_baseline.guard import act_gpu_gate

INTERVAL = 5
BASELINE = 120
TARGET = 250000
COOLDOWN = 60
STOP = False
ACTIVE = {"initializing", "running", "validating", "waiting_validation", "smoke"}


def stop(_signum, _frame):
    global STOP
    STOP = True


def info(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def gpus():
    result = {}
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=12)
    for gpu in ET.fromstring(xml).findall("gpu"):
        def number(key):
            value = gpu.findtext(key, "N/A").split()[0]
            return float(value) if value != "N/A" else None

        uuid = gpu.findtext("uuid")
        result[uuid] = {
            "uuid": uuid, "name": gpu.findtext("product_name"), "total_mib": number("fb_memory_usage/total"),
            "used_mib": number("fb_memory_usage/used"), "utilization": number("utilization/gpu_util"),
            "temperature": number("temperature/gpu_temp"),
            "thermal_limit": number("temperature/gpu_temp_max_gpu_threshold"),
            "thermal_target": number("temperature/gpu_target_temperature"),
            "power_w": number("gpu_power_readings/instant_power_draw"),
            "throttles": [tag.tag for tag in gpu.findall("clocks_event_reasons/*") if tag.text == "Active"],
        }
    return result


def observe_rate(window, duration=BASELINE):
    if len(window) < 2 or window[-1][0] - window[0][0] < duration:
        return None
    return (window[-1][1] - window[0][1]) / (window[-1][0] - window[0][0]) or None


def predict_finish(remaining, assignments, rates, solo, devices):
    if not devices or any(task not in solo or solo[task] <= 0 for task in remaining if remaining[task] > 0):
        return None
    lanes = {gpu: 0.0 for gpu in devices}
    for gpu in devices:
        active = {task: float(remaining[task]) for task, assigned in assignments.items()
                  if assigned == gpu and remaining.get(task, 0) > 0}
        while active:
            speed = {task: (rates.get(task, solo[task]) if len(active) > 1 else solo[task]) for task in active}
            duration = min(active[task] / speed[task] for task in active)
            lanes[gpu] += duration
            active = {task: left - speed[task] * duration
                      for task, left in active.items() if left > speed[task] * duration + 1e-5}
    for task in TASKS:
        if remaining.get(task, 0) > 0 and task not in assignments:
            gpu = min(lanes, key=lanes.get)
            lanes[gpu] += remaining[task] / solo[task]
    return max(lanes.values())


def task_status(task):
    return info(STORE / "outputs" / task / "status.json")


def smoke_status(task):
    return info(STORE / "outputs" / task / "smoke_test.json")


def is_live_dp(status):
    if status.get("state") not in ACTIVE or not status.get("pid"):
        return False
    try:
        process = psutil.Process(status["pid"])
        return "dp_baseline.train" in process.cmdline() and process.cwd() == str(ROOT)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


@dataclass
class Job:
    process: subprocess.Popen
    task: str
    gpu: str
    micro: int
    smoke: bool
    stopping: str | None = None
    signalled: bool = False


class Scheduler:
    def __init__(self):
        self.jobs = {}
        self.failures = {}
        self.micro = {}
        self.blocked_trials = set()
        self.cooldown_until = {}
        self.windows = {task: deque(maxlen=40) for task in TASKS}
        self.health_windows = {}
        self.solo = {}
        self.trial = None
        self.previous_disk = None
        self.previous_wall = None
        self.mode = ()
        self.solo_logged = set()
        self.last_wait = None
        self.known_rates = {}
        self.cost_path = STORE / "logs/performance_profiles.json"
        saved = info(self.cost_path)
        self.solo.update(saved.get("solo", {}))
        self.known_rates.update(saved.get("modes", {}))

    def event(self, kind, **details):
        event = {"time": now(), "event": kind, **details}
        with (STORE / "logs/scheduler.jsonl").open("a") as stream:
            print(json.dumps(event, ensure_ascii=False), file=stream)
        if kind != "sample":
            print(json.dumps(event, ensure_ascii=False), flush=True)

    def launch(self, task, gpu, smoke):
        previous = task_status(task)
        passed = smoke_status(task)
        micro = self.micro.get(task, previous.get("micro_batch", passed.get("micro_batch", 16)))
        if previous.get("state") == "oom" and task not in self.micro:
            micro = micro // 2
            if micro == 0:
                self.failures[task] = "Previous CUDA OOM at micro batch 1"
                return
        command = [sys.executable, "-u", "-m", "dp_baseline.train", task, "--micro-batch", str(micro)]
        if smoke:
            command.append("--smoke-only")
        path = STORE / "logs" / task / ("smoke.log" if smoke else "train.log")
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FR3_DP_GPU_UUID=gpu,
                           FR3_DP_TRAIN_LOG=str(path), TMPDIR="/tmp", PYTHONDONTWRITEBYTECODE="1")
        with path.open("a") as output:
            process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=environment)
        self.jobs[task] = Job(process, task, gpu, micro, smoke)
        self.event("launch", task=task, pid=process.pid, gpu=gpu, smoke=smoke, micro_batch=micro,
                   command=command, log=str(path), resumes=(STORE / "outputs" / task / "checkpoints/latest").is_dir())

    def request_stop(self, job, reason):
        if job.stopping is None:
            job.stopping = reason
            self.event("pause_requested", task=job.task, pid=job.process.pid, reason=reason)
        if not job.signalled and task_status(job.task).get("pid") == job.process.pid and job.process.poll() is None:
            job.process.send_signal(signal.SIGUSR1)
            job.signalled = True

    def reap(self):
        for task, job in list(self.jobs.items()):
            code = job.process.poll()
            if code is None:
                if job.stopping:
                    self.request_stop(job, job.stopping)
                continue
            del self.jobs[task]
            status = task_status(task)
            self.event("exit", task=task, pid=job.process.pid, code=code, state=status.get("state"),
                       step=status.get("step"), reason=job.stopping)
            if code == 75:
                if job.micro > 1:
                    self.micro[task] = job.micro // 2
                    peers = tuple(name for name, entry in self.jobs.items() if entry.gpu == job.gpu)
                    if peers:
                        self.blocked_trials.add((task, job.gpu, peers))
                else:
                    self.failures[task] = "CUDA OOM with micro batch 1"
            elif code != 0:
                self.failures[task] = status.get("reason") or f"DP worker exited {code}"
            if self.trial and self.trial["candidate"] == task:
                self.trial = None

    def host(self):
        moment = time.monotonic()
        mem = psutil.virtual_memory()
        counters = psutil.disk_io_counters(perdisk=True)
        disks = {}
        if self.previous_disk is not None:
            dt = moment - self.previous_wall
            for name, current in counters.items():
                if name not in self.previous_disk or not name.startswith(("sd", "nvme")):
                    continue
                old = self.previous_disk[name]
                disks[name] = {
                    "busy_fraction": (current.busy_time - old.busy_time) / dt / 1000,
                    "read_mib_s": (current.read_bytes - old.read_bytes) / dt / 2**20,
                    "write_mib_s": (current.write_bytes - old.write_bytes) / dt / 2**20,
                }
        self.previous_disk, self.previous_wall = counters, moment
        return {"cpu_percent": psutil.cpu_percent(), "available_gib": mem.available / GIB, "disks": disks}

    def transition(self):
        mode = tuple((name, job.gpu) for name, job in self.jobs.items() if not job.smoke)
        if mode != self.mode:
            self.mode = mode
            self.health_windows.clear()
            for window in self.windows.values():
                window.clear()
            self.event("mode", assignments=mode)

    def sample(self, hardware, states):
        t = time.monotonic()
        for gpu, sample in hardware.items():
            self.health_windows.setdefault(gpu, deque(maxlen=40)).append((t, sample))
        for task, job in self.jobs.items():
            status = states[task]
            if not job.smoke and not job.stopping and status.get("state") == "running" and status.get("pid") == job.process.pid:
                self.windows[task].append((t, status["step"]))
        return {name: rate for name, window in self.windows.items() if (rate := observe_rate(window)) is not None}

    def profile(self, rates, assignments, states, host):
        updated = False
        for device in set(assignments.values()):
            group = tuple(task for task in TASKS if assignments.get(task) == device)
            if not all(task in rates for task in group):
                continue
            key = f"{device}/" + ",".join(group)
            measured = {task: rates[task] for task in group}
            if len(group) == 1:
                task = group[0]
                self.solo[task] = measured[task]
                pid = self.jobs[task].process.pid
                if pid not in self.solo_logged:
                    self.solo_logged.add(pid)
                    health = [sample for _, sample in self.health_windows.get(device, ())]
                    self.event("solo_baseline", task=task, pid=pid, gpu=device, steps_s=measured[task],
                               window_seconds=self.windows[task][-1][0] - self.windows[task][0][0],
                               peak_used_mib=max((gpu["used_mib"] for gpu in health), default=None),
                               peak_reserved_mib=states[task].get("peak_reserved_mib"),
                               median_gpu_utilization=statistics.median(gpu["utilization"] for gpu in health) if health else None,
                               max_temperature=max((gpu["temperature"] for gpu in health), default=None),
                               data_wait_fraction=states[task].get("data_wait_fraction"), host=host)
            self.known_rates[key] = measured
            updated = True
        if updated:
            atomic_json(self.cost_path, {"solo": self.solo, "modes": self.known_rates})

    def decision(self, hardware, host, states, measured):
        if STOP:
            for job in self.jobs.values():
                self.request_stop(job, "DP scheduler shutdown")
            return not self.jobs
        if not hardware:
            return False
        gate, message, _ = act_gpu_gate()
        if not gate:
            for job in self.jobs.values():
                self.request_stop(job, message)
            return False
        for task in TASKS:
            request = STORE / "logs" / task / "resume.request"
            if request.is_file() and task not in self.jobs and not is_live_dp(states[task]):
                request.unlink()
                self.failures.pop(task, None)
                self.micro.pop(task, None)
                self.blocked_trials = {key for key in self.blocked_trials if key[0] != task}
                self.event("resume_requested", task=task)
        if self.failures:
            # Keep independent queued tasks eligible while preserving the failed task's state.
            if all(name in self.failures or states[name].get("state") == "complete" for name in TASKS) and not self.jobs:
                return True
        health_global = host["available_gib"] >= 8
        for gpu, health in hardware.items():
            group = [job for job in self.jobs.values() if job.gpu == gpu]
            if not group:
                continue
            job = group[-1]
            if job.stopping:
                continue
            reasons = []
            if not health_global:
                reasons.append("host available memory below 8 GiB")
            memory_pressure = health["used_mib"] > 0.90 * health["total_mib"]
            if memory_pressure:
                reasons.append("GPU memory above 90%")
            if self.overheated(health):
                reasons.append("GPU hardware thermal limit or unavailable temperature reading")
            elif len(group) > 1 and not self.cool(health, 1):
                reasons.append("GPU thermal headroom exhausted in shared mode")
            if not reasons:
                continue
            peers = tuple(entry.task for entry in group[:-1])
            if peers:
                self.blocked_trials.add((job.task, gpu, peers))
            elif memory_pressure and job.micro > 1:
                self.micro[job.task] = job.micro // 2
            self.cooldown_until[gpu] = time.monotonic() + COOLDOWN
            self.request_stop(job, ", ".join(reasons))
            if self.trial and self.trial["candidate"] == job.task:
                self.trial = None
        if any(job.stopping for job in self.jobs.values()):
            return False

        untested = [task for task in TASKS if task not in self.failures and not smoke_status(task).get("passed")
                    and not (STORE / "outputs" / task / "checkpoints/latest").is_dir()]
        if untested:
            if not self.jobs and health_global:
                free = self.select_unused(hardware, states, 4000)
                if free:
                    self.launch(untested[0], free, smoke=True)
            return False

        assignments = {task: job.gpu for task, job in self.jobs.items() if not job.smoke}
        rates = self.solo.copy()
        for task in TASKS:
            if (rate := smoke_status(task).get("steps_per_second")):
                rates.setdefault(task, rate)
        remaining = {task: max(0, TARGET - states[task].get("step", 0)) for task in TASKS if task not in self.failures}
        devices = list(hardware)
        if self.trial:
            trial = self.trial
            task, gpu, peers = trial["candidate"], trial["gpu"], trial["peers"]
            if task not in assignments:
                self.trial = None
            elif any(peer not in assignments for peer in peers):
                self.event("trial_kept", task=task, reason="DP incumbent completed")
                self.trial = None
            elif all(name in measured for name in (*peers, task)):
                before = predict_finish(remaining, {a: g for a, g in assignments.items() if a != task},
                                        trial["rates"], rates, devices)
                after = predict_finish(remaining, assignments, measured, rates, devices)
                if before is not None and after is not None:
                    keep = after <= before * 0.95
                    self.event("trial_kept" if keep else "trial_rejected", task=task, peers=peers,
                               baseline_eta_seconds=before, concurrent_eta_seconds=after, rates=measured)
                    if not keep:
                        self.blocked_trials.add((task, gpu, peers))
                        self.request_stop(self.jobs[task], "Shared DP mode failed the 5% makespan improvement")
                    self.trial = None
            return False

        for gpu in devices:
            group = [task for task in assignments if assignments[task] == gpu]
            if len(group) > 1 and all(task in measured for task in group):
                solo_seconds = sum(remaining[task] / rates[task] for task in group)
                shared = predict_finish({task: remaining[task] for task in group},
                                        {task: gpu for task in group}, measured, rates, [gpu])
                disk_busy = any(disk.get("busy_fraction", 0) > 0.90 for disk in host["disks"].values())
                waiting = max(states[task].get("data_wait_fraction") or 0 for task in group)
                if shared is not None and (shared > solo_seconds * 1.05 or
                                           (shared >= solo_seconds and disk_busy and waiting >= 0.85)):
                    task = group[-1]
                    self.blocked_trials.add((task, gpu, tuple(group[:-1])))
                    self.request_stop(self.jobs[task], "Sustained DP throughput decline")
                    return False

        waiting = [task for task in TASKS if task not in self.jobs and task not in self.failures
                   and not is_live_dp(states[task]) and states[task].get("state") != "complete"]
        if not waiting:
            return not self.jobs and not any(is_live_dp(s) for s in states.values())
        candidate = waiting[0]
        if not health_global or any(name not in measured for name in assignments):
            return False
        expected = smoke_status(candidate).get("peak_reserved_mib", 4000) * 1.2
        free = self.select_unused(hardware, states, expected)
        if free:
            self.launch(candidate, free, smoke=False)
            return False
        for gpu, health in hardware.items():
            peers = tuple(task for task in assignments if assignments[task] == gpu)
            if not peers or (candidate, gpu, peers) in self.blocked_trials or self.cooling_down(gpu):
                continue
            window = self.health_windows.get(gpu, ())
            if len(window) < 2 or window[-1][0] - window[0][0] < BASELINE:
                continue
            samples = [sample for _, sample in window]
            if (statistics.median(sample["utilization"] for sample in samples) >= 75
                    or max(sample["used_mib"] for sample in samples) + expected >= 0.90 * health["total_mib"]
                    or not self.cool(health, 8)):
                continue
            self.trial = {"candidate": candidate, "gpu": gpu, "peers": peers, "rates": dict(measured)}
            self.launch(candidate, gpu, smoke=False)
            break
        return False

    @staticmethod
    def overheated(gpu):
        return (gpu["temperature"] is None or gpu["thermal_limit"] is None
                or gpu["temperature"] >= gpu["thermal_limit"] - 3
                or "clocks_event_reason_hw_thermal_slowdown" in gpu["throttles"])

    @staticmethod
    def cool(gpu, buffer):
        target = gpu["thermal_target"] or gpu["thermal_limit"]
        return (not Scheduler.overheated(gpu) and gpu["temperature"] < target - buffer
                and not any("thermal_slowdown" in tag for tag in gpu["throttles"]))

    def select_unused(self, hardware, states, expected):
        owned = {job.gpu for job in self.jobs.values()}
        owned |= {status.get("gpu") for task, status in states.items() if task not in self.jobs and is_live_dp(status)}
        eligible = [gpu for gpu, sample in hardware.items() if gpu not in owned and self.cool(sample, 8)
                    and not self.cooling_down(gpu)
                    and sample["used_mib"] + expected <= 0.9 * sample["total_mib"]
                    and sample["utilization"] < 75]
        return max(eligible, key=lambda gpu: ("RTX A6000" in hardware[gpu]["name"],
                   hardware[gpu]["total_mib"] - hardware[gpu]["used_mib"])) if eligible else None

    def cooling_down(self, gpu):
        return time.monotonic() < self.cooldown_until.get(gpu, 0)

    def publish(self, task_states, hardware, host, measured):
        gate, reason, act = act_gpu_gate()
        if not gate and reason != self.last_wait:
            self.event("waiting_for_act", reason=reason)
        self.last_wait = reason if not gate else None
        rates = dict(self.solo)
        assignments = {task: job.gpu for task, job in self.jobs.items() if not job.smoke}
        assignment_rates = rates.copy()
        assignment_rates.update(measured)
        for task in TASKS:
            if speed := smoke_status(task).get("steps_per_second"):
                rates.setdefault(task, speed)
        remaining = {task: max(0, TARGET - state.get("step", 0)) for task, state in task_states.items()}
        dp_eta = predict_finish(remaining, assignments, assignment_rates, rates, list(hardware))
        act_remaining = [state.get("eta_seconds") for state in act.values() if state.get("state") != "complete"]
        act_eta = (
            0 if gate else
            max(act_remaining) if act_remaining and all(value is not None for value in act_remaining) else None
        )
        for task, state in task_states.items():
            if task in self.failures:
                state.update(state="failed", reason=self.failures[task])
            elif task not in self.jobs and state.get("state") != "complete" and not is_live_dp(state):
                state.update(state="waiting_for_gpu" if gate else "waiting_for_act", pid=None)
            rate = assignment_rates.get(task) or rates.get(task)
            state["estimated_remaining_seconds"] = remaining[task] / rate if rate else None
        result = {"time": now(), "pid": os.getpid(), "act_gpu_released": gate, "gate_reason": reason,
                  "act": act, "tasks": task_states, "gpus": hardware, "host": host,
                  "act_eta_seconds": act_eta, "dp_eta_seconds": dp_eta,
                  "global_eta_seconds": act_eta + dp_eta if act_eta is not None and dp_eta is not None else None,
                  "dp_eta_basis": "measured workload rates when available", "trial": self.trial}
        atomic_json(STORE / "logs/scheduler_status.json", result)
        self.event("sample", status=result)

    def run(self):
        contract = STORE / "reports/data_audit.json"
        if not contract.is_file():
            raise RuntimeError("Complete DP preflight before starting the scheduler")
        while True:
            self.reap()
            self.transition()
            try:
                hardware = gpus()
            except (OSError, ET.ParseError, subprocess.SubprocessError) as error:
                self.event("telemetry_failed", reason=str(error))
                hardware = {}
            host = self.host()
            states = {task: task_status(task) for task in TASKS}
            measured = self.sample(hardware, states)
            active = {task: job.gpu for task, job in self.jobs.items() if not job.smoke}
            self.profile(measured, active, states, host)
            self.publish({key: dict(value) for key, value in states.items()}, hardware, host, measured)
            if self.decision(hardware, host, states, measured):
                self.event("scheduler_finished", failures=self.failures, shutdown=STOP)
                return
            time.sleep(INTERVAL)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with lock(STORE / "scheduler.lock", blocking=False):
        Scheduler().run()
