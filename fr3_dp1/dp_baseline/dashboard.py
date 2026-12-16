"""Assemble a local dashboard without changing ACT event files or services."""
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from torch.utils.tensorboard import SummaryWriter

from dp_baseline.config import ACT_ROOT, ROOT, STORE, TASKS, atomic_json, now, read_json


def free_port():
    for port in range(6007, 6100):
        with socket.socket() as handle:
            try:
                handle.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("Could not reserve a localhost dashboard port")


def main():
    root = STORE / "tensorboard"
    for task in TASKS:
        act = root / "ACT" / task
        dp = root / "DP" / task
        act.mkdir(parents=True, exist_ok=True)
        dp.mkdir(parents=True, exist_ok=True)
        for event in (ACT_ROOT / "outputs" / task / "tensorboard").glob("events.out.tfevents.*"):
            link = act / event.name
            if not link.exists():
                link.symlink_to(event.resolve(strict=True))
        if not list(dp.glob("events.out.tfevents.*")):
            with SummaryWriter(str(dp)) as writer:
                writer.add_text("experiment", f"DP/{task} • formal curves appear after the first optimizer update", 0)
    status = STORE / "logs/tensorboard.json"
    unit = "fr3-dp1-tensorboard"
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=False).returncode == 0
    if active and status.is_file():
        port = read_json(status)["port"]
    else:
        port = free_port()
        subprocess.run(["systemd-run", "--user", "--unit", unit, f"--working-directory={ROOT}",
                        "--property=Restart=on-failure", "--property=RestartSec=5", "--property=Nice=10",
                        sys.executable, "-m", "tensorboard.main", "--logdir", str(root),
                        "--host", "127.0.0.1", "--port", str(port), "--reload_interval", "10",
                        "--load_fast=false"], check=True)
        atomic_json(status, {"port": port, "url": f"http://127.0.0.1:{port}/", "unit": unit, "time": now()})
    url = f"http://127.0.0.1:{port}/"
    expected = tuple(f"{group}/{task}" for group in ("ACT", "DP") for task in TASKS)
    for _ in range(30):
        try:
            with urlopen(url + "data/runs", timeout=3) as response:
                from json import load
                runs = load(response)
            if all(run in runs for run in expected):
                print(url, runs, flush=True)
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"TensorBoard did not expose the six runs at {url}")


if __name__ == "__main__":
    main()
