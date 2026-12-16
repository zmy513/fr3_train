"""Generate the local ACT adapter from the installed, checksum-verified upstream module."""
import hashlib
import inspect
from pathlib import Path
import subprocess

from lerobot.policies.act import modeling_act

from fr3_act.config import ROOT, UPSTREAM, atomic_json

if __name__ == "__main__":
    upstream = ROOT / "third_party/lerobot_tactile"
    sha = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if sha != UPSTREAM:
        raise SystemExit(f"Expected upstream {UPSTREAM}, got {sha}")
    installed = Path(inspect.getfile(modeling_act))
    relative = "src/lerobot/policies/act/modeling_act.py"
    original = subprocess.check_output(["git", "-C", str(upstream), "show", f"{sha}:{relative}"])
    if installed.read_bytes() != original:
        raise SystemExit(f"Installed ACT module differs from the pinned checkout: {installed}")
    target = ROOT / "fr3_act/_act_adapter.py"
    patch = ROOT / "fr3_act/upstream_act.patch"
    subprocess.run(["patch", "--batch", "--silent", "-o", str(target), str(installed), str(patch)], check=True)
    atomic_json(ROOT / "logs/act_source.json", {
        "commit": sha, "installed_module": str(installed),
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    })
