"""Fetch and checksum the public visual backbone initialization once."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import hf_hub_download
import torch
from torchvision.models import ResNet18_Weights

from fr3_act.config import ROOT


def valid(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def main():
    assets = json.loads((ROOT / "configs/public_pretrained_assets.json").read_text())
    for item in assets:
        relpath = Path(item["path"])
        digest, size = item["sha256"], item["bytes"]
        dino = len(relpath.parts) > 1
        target = ROOT / relpath if dino else Path(torch.hub.get_dir()) / "checkpoints" / relpath
        if valid(target, size, digest):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            downloaded = Path(temporary) / target.name
            if dino:
                repo, revision = item["source"].split("@", 1)
                shutil.copyfile(hf_hub_download(repo, target.name, revision=revision), downloaded)
            else:
                torch.hub.download_url_to_file(ResNet18_Weights.IMAGENET1K_V1.url, str(downloaded), digest)
            if not valid(downloaded, size, digest):
                raise RuntimeError(f"Checksum mismatch for {item['source']}/{target.name}")
            downloaded.replace(target)


if __name__ == "__main__":
    main()
