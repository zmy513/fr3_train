"""Render raw, ROI, crop and final-size panels for representative motion stages."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from fr3_act.audit import RGB
from fr3_act.config import CAMERAS, ROOT, TASKS, config
from fr3_act.images import crop_rgb, resize_rgb


def render(cfg):
    task = cfg["task"]
    root = ROOT / "datasets" / task
    report = json.loads((root / "dataset_report.json").read_text())
    selected = [row for row in report["episodes"] if row.get("split")]
    if not selected:
        raise ValueError(f"{task} has no finalized audit selection")
    preview = root / "crop_preview"
    preview.mkdir(exist_ok=True)
    settings = cfg["image_preprocessing"]
    labels = ("Raw RGB", "Fixed ROI", "320 x 580 crop", "224 x 406 input")
    findings = []
    for row in (selected[0], selected[len(selected) // 2], selected[-1]):
        path = Path(row["path"])
        with h5py.File(path, "r") as handle:
            command = handle["actions/gello_gripper_cmd"][:]
            ticks = np.arange(len(command))
            allowed = ticks[~np.isin(ticks, row["invalid_rows"])]
            closes = np.flatnonzero(np.diff(command) < 0)
            opens = np.flatnonzero(np.diff(command) > 0)
            grasp = int(closes[np.argmin(abs(closes - len(command) * 0.25))]) if closes.size else len(command) // 4
            release = opens[opens > grasp]
            placement = int(release[-1]) if release.size else (len(command) * 3) // 4
            steps = (("initial", 0), ("grasp", grasp), ("transport", (grasp + placement) // 2),
                     ("placement", placement), ("final", len(command) - 1))
            for stage, index in steps:
                frame_index = int(allowed[np.argmin(abs(allowed - index))])
                wrists = handle[RGB[2]][frame_index]
                images = (handle[RGB[0]][frame_index], handle[RGB[1]][frame_index], wrists[0], wrists[1])
                canvas = np.full((4 * 520, 4 * 670, 3), 255, np.uint8)
                for i, (camera, raw) in enumerate(zip(CAMERAS, images, strict=True)):
                    crop = crop_rgb(raw, camera, settings)
                    drawn = raw.copy()
                    y0, y1, x0, x1 = settings["roi"][camera]
                    cv2.rectangle(drawn, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 30), 3)
                    for j, (title, image) in enumerate(zip(labels, (raw, drawn, crop, resize_rgb(crop, settings)), strict=True)):
                        x, y = j * 670 + 15, i * 520 + 32
                        image_h, image_w = image.shape[:2]
                        canvas[y:y + image_h, x:x + image_w] = image
                        cv2.putText(canvas, f"{camera} | {title}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
                target = preview / f"{path.stem}_{stage}_{frame_index:05d}.jpg"
                if not cv2.imwrite(str(target), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError(target)
                findings.append({"episode": path.name, "stage": stage, "frame": frame_index, "image": target.name})
    (preview / "index.json").write_text(json.dumps(findings, indent=2) + "\n")
    print(f"{task}: {len(findings)} preview sheets in {preview}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    render(config(args.task))
