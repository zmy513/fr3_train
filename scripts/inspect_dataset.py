"""Audit one task with the raw file handles opened read-only."""
import argparse

from fr3_act.audit import run
from fr3_act.config import TASKS, config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    run(config(args.task))
