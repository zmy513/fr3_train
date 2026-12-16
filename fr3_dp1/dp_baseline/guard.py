"""Read-only ACT ownership checks for all DP CUDA entry points."""
import subprocess

import psutil

from dp_baseline.config import ACT_ROOT, ACT_STORE, TASKS, read_json


def act_status():
    states = {}
    for task in TASKS:
        try:
            states[task] = read_json(ACT_ROOT / "outputs" / task / "status.json")
        except (FileNotFoundError, ValueError):
            states[task] = {"state": "unknown"}
    return states


def act_gpu_gate():
    states = act_status()
    pending = [task for task, status in states.items()
               if status.get("state") != "complete" or status.get("step") != status.get("target")]
    if pending:
        return False, f"ACT outstanding: {', '.join(pending)}", states
    for process in psutil.process_iter(["cmdline"], ad_value=[]):
        args = process.info["cmdline"] or []
        if "scripts.train" in args:
            try:
                if process.cwd() == str(ACT_ROOT) and process.status() != psutil.STATUS_ZOMBIE:
                    return False, f"ACT worker still present: {process.pid}", states
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        return False, f"Cannot confirm GPU ownership: {error}", states
    for line in result.stdout.splitlines():
        if f"{ACT_STORE}/envs/" in line:
            return False, f"ACT CUDA process still present: {line}", states
    return True, "All ACT tasks complete and ACT CUDA workers released", states


def require_act_gpu_release():
    ready, reason, _ = act_gpu_gate()
    if not ready:
        raise RuntimeError(reason)
