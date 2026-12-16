"""Create the storage layout used by the ACT and DP entry points."""
import os
from pathlib import Path

from fr3_act.config import ROOT, STORE, TASKS


def link_directory(entry, directory):
    directory.mkdir(parents=True, exist_ok=True)
    entry.parent.mkdir(parents=True, exist_ok=True)
    if entry.exists() or entry.is_symlink():
        if entry.resolve() != directory.resolve():
            raise FileExistsError(f"{entry} already points to another location")
    else:
        entry.symlink_to(directory, target_is_directory=True)


def main():
    dp = ROOT / "fr3_dp1"
    dp_store = Path(os.environ.get("FR3_DP_STORE", ROOT / ".work" / "dp")).expanduser().resolve()
    if STORE == dp_store:
        raise ValueError("ACT and DP need distinct output folders")
    for group in ("datasets", "outputs", "logs"):
        for task in TASKS:
            link_directory(ROOT / group / task, STORE / group / task)
    for group in ("outputs", "logs", "reports", "tensorboard"):
        link_directory(dp / group, dp_store / group)
    for task in TASKS:
        link_directory(dp / "datasets" / task, STORE / "datasets" / task)
        for group in ("outputs", "logs"):
            (dp_store / group / task).mkdir(parents=True, exist_ok=True)
    for base in (STORE, dp_store):
        (base / "tmp").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
