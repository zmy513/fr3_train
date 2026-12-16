"""Verify the audited episode order and split against the original training run."""
import hashlib
import json

from fr3_act.config import ROOT, TASKS


def fingerprint(split):
    membership = {
        partition: [(row["episode_index"], row["lowdim_sha256"]) for row in split[partition]]
        for partition in ("train", "validation", "test")
    }
    payload = json.dumps(membership, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def main():
    expected = json.loads((ROOT / "configs/reference_episode_splits.json").read_text())
    mismatched = []
    for task in TASKS:
        manifest = ROOT / "datasets" / task / "dataset_split.json"
        actual = fingerprint(json.loads(manifest.read_text()))
        if actual == expected[task]:
            print(f"{task} matches the original episode split")
        else:
            mismatched.append(task)
    if mismatched:
        raise SystemExit(f"Different episode order, membership, or low-dimensional contents: {', '.join(mismatched)}")


if __name__ == "__main__":
    main()
