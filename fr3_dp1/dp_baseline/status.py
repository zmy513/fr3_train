"""Summarize the live ACT/DP state and keep the original JSON available."""
import argparse
from datetime import timedelta

from dp_baseline.config import STORE, read_json


def duration(seconds):
    return str(timedelta(seconds=round(seconds))) if seconds is not None else "pending measurement"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    path = STORE / "logs/scheduler_status.json"
    if options.json:
        print(path.read_text(), end="")
        return
    report = read_json(path)
    print(f"{report['time']}  Scheduler PID {report['pid']}  |  {report['gate_reason']}")
    print(f"{'Run':<16} {'State':<20} {'Updates':>15} {'PID':>10} {'Steps/s':>10}  ETA")
    for prefix, group in (("ACT", report["act"]), ("DP", report["tasks"])):
        for task, item in group.items():
            speed = item.get("steps_per_second")
            remaining = item.get("estimated_remaining_seconds") if prefix == "DP" else item.get("eta_seconds")
            updates = f"{item.get('step', 0):,}/{item.get('target', 250000):,}"
            rate = f"{speed:.3f}" if speed else "-"
            pid = item.get("pid") if item.get("state") != "complete" else None
            print(f"{prefix + '/' + task:<16} {item.get('state', 'unknown'):<20} {updates:>15} "
                  f"{str(pid or '-'):>10} {rate:>10}  {duration(remaining)}")
    print(f"DP ETA {duration(report['dp_eta_seconds'])}  |  ACT + DP ETA {duration(report['global_eta_seconds'])}")


if __name__ == "__main__":
    main()
