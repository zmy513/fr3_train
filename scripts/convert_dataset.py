"""Convert one audited task to local LeRobot Dataset format."""
import argparse

from fr3_act.config import TASKS, config
from fr3_act.conversion import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    run(config(args.task))
