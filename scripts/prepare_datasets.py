"""Audit, preview, and convert the three independent real demonstration sets."""
import argparse
from datetime import datetime
import json
import os
import time
import traceback

import psutil

from fr3_act.audit import run as audit
from fr3_act.config import ROOT, TASKS, atomic_json, config
from fr3_act.conversion import run as convert
from fr3_act.engine import lock
from scripts.preview_crop import render


def prepare(task, adopt_pid=None):
    cfg = config(task)
    logs = ROOT / "logs" / task
    target = ROOT / "datasets" / task
    report = target / "dataset_report.json"

    def state(phase, **details):
        atomic_json(logs / "prepare_status.json", {
            "task": task, "pid": os.getpid(), "state": phase, "time": datetime.now().astimezone().isoformat(),
            **details,
        })
        print(f"{task} PREPARE {phase} {details}", flush=True)

    with lock(logs / "prepare.lock", blocking=False):
        try:
            if adopt_pid:
                try:
                    existing = psutil.Process(adopt_pid)
                    command = existing.cmdline()
                    if "scripts.inspect_dataset" in command and command[-1] == task:
                        state("auditing", audit_pid=adopt_pid)
                        while existing.is_running() and existing.status() != psutil.STATUS_ZOMBIE:
                            time.sleep(5)
                except psutil.NoSuchProcess:
                    pass
            if not report.is_file():
                state("auditing")
                audit(cfg)
            status = json.loads(report.read_text())
            if not status["ready"]:
                state("blocked", reason="fewer than 100 eligible episodes after auditable substitutions")
                return False
            if not (target / "crop_preview/index.json").is_file():
                state("previewing")
                render(cfg)
            state("converting")
            results = convert(cfg)
            state("ready", episodes=results["episodes"], frames=results["frames"])
            return True
        except Exception as error:
            state("blocked" if report.is_file() and not json.loads(report.read_text()).get("ready")
                  else "failed", reason=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="TASK")
    parser.add_argument("--adopt-bar-audit", type=int)
    args = parser.parse_args()
    tasks = args.tasks or TASKS
    if invalid := set(tasks).difference(TASKS):
        parser.error(f"Unknown tasks: {', '.join(sorted(invalid))}")
    passed = [prepare(task, args.adopt_bar_audit if task == TASKS[0] else None) for task in tasks]
    raise SystemExit(0 if all(passed) else 1)
