"""Encode cropped RGB into stock LeRobot video and parquet storage."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import av
import cv2
import h5py
import numpy as np

from fr3_act.audit import cache_location, lowdim, rgb_blocks, timebase
from fr3_act.config import CAMERAS, IMAGE_KEYS, ROOT, atomic_json
from lerobot.datasets.io_utils import write_info, write_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset

STATE_NAMES = [*[f"q{i}" for i in range(1, 8)], *[f"dq{i}" for i in range(1, 8)], "gPO"]
ACTION_NAMES = [*[f"gello_q{i}" for i in range(1, 8)], "gello_gripper_cmd"]


def features(config):
    crop_shape = (*config["image_preprocessing"]["crop_hw"], 3)
    result = {key: {"dtype": "video", "shape": crop_shape, "names": ["height", "width", "channels"]}
              for key in IMAGE_KEYS}
    result["observation.state"] = {"dtype": "float32", "shape": (15,), "names": STATE_NAMES}
    result["action"] = {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES}
    return result


def encode_video(path, frames, fps, video):
    options = {"crf": str(video["crf"]), "g": str(video["gop"]), "threads": str(video["encoder_threads"]),
               "preset": "veryfast"}
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream(video["codec"], fps, options=options)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = video["pixel_format"]
        stream.time_base = Fraction(1, fps)
        for i, image in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    psnr = []
    sample = {0, len(frames) // 2, len(frames) - 1}
    decoded = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.pix_fmt != video["pixel_format"] or stream.average_rate != fps:
            raise ValueError(f"{path}: unexpected encoding {stream.pix_fmt}/{stream.average_rate}")
        for i, frame in enumerate(container.decode(video=0)):
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - i / fps) > 0.0001:
                raise ValueError(f"{path}: invalid frame {i} timestamp")
            if i in sample:
                rgb = frame.to_ndarray(format="rgb24")
                psnr.append(float(cv2.PSNR(frames[i], rgb)))
            decoded += 1
    if decoded != len(frames):
        raise ValueError(f"{path}: got {decoded} video frames, expected {len(frames)}")
    return {"bytes": path.stat().st_size, "frames": decoded, "sample_psnr_db": psnr}


def source_arrays(row, cfg):
    path = Path(row["path"])
    stat = path.stat()
    if stat.st_mtime_ns != row["mtime_ns"] or stat.st_size != row["size_bytes"]:
        raise ValueError(f"Source changed since audit: {path}")
    n = row["frames"]
    pp = cfg["image_preprocessing"]
    fps = int(row["fps"])
    cache = cache_location(ROOT / "datasets" / cfg["task"], row, pp)
    with h5py.File(path, "r", rdcc_nbytes=32 * 2**20) as handle:
        state, action = lowdim(handle)
        clock, _ = timebase(handle, n, fps)
        # The container is constant-rate. Refuse timestamps that would index another RGB frame.
        if np.max(abs(clock - np.arange(n) / fps)) >= 0.5 / fps:
            raise ValueError(f"{path}: timestamps drift outside the recorded CFR frame slots")
        if cache.is_file():
            with h5py.File(cache, "r") as prepared:
                frames = [prepared[camera][:] for camera in CAMERAS]
        else:
            frames = [np.empty((n, *pp["crop_hw"], 3), dtype=np.uint8) for _ in CAMERAS]
            for stream, start, stop, block in rgb_blocks(handle):
                views = ((stream, block),) if stream < 2 else ((2, block[:, 0]), (3, block[:, 1]))
                for camera, image in views:
                    y0, y1, x0, x1 = pp["roi"][CAMERAS[camera]]
                    frames[camera][start:stop] = image[:, y0:y1, x0:x1]
    return frames, state.astype(np.float32), action.astype(np.float32), clock


def staged_episode(cfg, row, stage, pending_bytes=0):
    index = row["episode_index"]
    episode = stage / f"{index:03}"
    pinned = {"path": row["path"], "mtime_ns": row["mtime_ns"], "size_bytes": row["size_bytes"],
              "frames": row["frames"], "video": cfg["video"], "image_preprocessing": cfg["image_preprocessing"]}
    done = episode / "verified.json"
    if done.is_file():
        existing = json.loads(done.read_text())
        if existing["input"] == pinned and all((episode / f"{cam}.mp4").is_file() for cam in CAMERAS):
            cache_location(ROOT / "datasets" / cfg["task"], row, cfg["image_preprocessing"]).unlink(missing_ok=True)
            return episode, existing
        raise ValueError(f"Staged episode belongs to a different input: {episode}")
    if shutil.disk_usage(stage).free < max(10 * 2**30, pending_bytes):
        raise OSError(f"Insufficient SSD space for conversion and weights: {stage}")
    fps = int(row["fps"])
    with tempfile.TemporaryDirectory(dir=stage, prefix=f".{index:03}-") as temp:
        tmp = Path(temp)
        frames, state, action, clock = source_arrays(row, cfg)
        with ThreadPoolExecutor(max_workers=len(CAMERAS)) as pool:
            jobs = {cam: pool.submit(encode_video, tmp / f"{cam}.mp4", images, fps, cfg["video"])
                    for cam, images in zip(CAMERAS, frames, strict=True)}
            report = {cam: result.result() for cam, result in jobs.items()}
        record = {"input": pinned, "video": report}
        np.savez(tmp / "frames.npz", state=state, action=action, timestamp=clock)
        atomic_json(tmp / "verified.json", record)
        tmp.rename(episode)
    cache_location(ROOT / "datasets" / cfg["task"], row, cfg["image_preprocessing"]).unlink(missing_ok=True)
    return episode, record


def save_staged(writer, dir_path, task, fps):
    """Use LeRobot's writer without accumulating dataset-wide stats from validation."""
    episode_index = writer.meta.total_episodes
    with np.load(dir_path / "frames.npz") as saved:
        state, action, timestamps = saved["state"], saved["action"], saved["timestamp"]
    n = len(state)
    writer.meta.save_episode_tasks([task])
    data = {
        "observation.state": state, "action": action, "timestamp": timestamps.astype(np.float32),
        "frame_index": np.arange(n, dtype=np.int64), "episode_index": np.full(n, episode_index, np.int64),
        "index": np.arange(writer.meta.total_frames, writer.meta.total_frames + n, dtype=np.int64),
        "task_index": np.full(n, writer.meta.get_task_index(task), np.int64),
    }
    metadata = writer._save_episode_data(data)
    for key, camera in zip(IMAGE_KEYS, CAMERAS, strict=True):
        chunk, file = divmod(episode_index, writer.meta.chunks_size)
        target = writer.root / writer.meta.video_path.format(video_key=key, chunk_index=chunk, file_index=file)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(dir_path / f"{camera}.mp4", target)
        if episode_index == 0:
            writer.meta.update_video_info(key)
        metadata.update({
            f"videos/{key}/chunk_index": chunk, f"videos/{key}/file_index": file,
            f"videos/{key}/from_timestamp": 0.0, f"videos/{key}/to_timestamp": n / fps,
        })
    writer.meta.save_episode(episode_index, n, [task], {}, metadata)


def run(cfg):
    task = cfg["task"]
    folder = (ROOT / "datasets" / task).resolve()
    report_path = folder / "dataset_report.json"
    report = json.loads(report_path.read_text())
    if not report["ready"]:
        raise ValueError(f"Audit is blocked for {task}")
    fingerprint = hashlib.sha256(report_path.read_bytes()).hexdigest()
    rows = sorted((r for r in report["episodes"] if "episode_index" in r), key=lambda r: r["episode_index"])
    cfg["dataset_fingerprint"] = fingerprint
    fps = int(rows[0]["fps"])
    if len(rows) != 100 or any(row["fps"] != fps for row in rows):
        raise ValueError("Expected 100 episodes at a single nominal video rate")
    if [row["episode_index"] for row in rows] != list(range(100)):
        raise ValueError("Audit episode indices are not contiguous")
    final = folder / "lerobot"
    if final.exists():
        info = json.loads((folder / "conversion_report.json").read_text())
        if info["dataset_fingerprint"] != fingerprint or info["video"] != cfg["video"]:
            raise ValueError(f"{final}: conversion belongs to another audit")
        return info
    stage = folder / ".conversion_staging"
    stage.mkdir(exist_ok=True)
    reports = {}
    total_frames = sum(row["frames"] for row in rows)
    bytes_written, frames_written = 0, 0
    for row in rows:
        remaining = total_frames - frames_written
        scheduled_bytes = int(remaining * bytes_written / max(frames_written, 1) * 1.25) + 32 * 2**30
        _, result = staged_episode(cfg, row, stage, scheduled_bytes)
        reports[str(row["episode_index"])] = result["video"]
        bytes_written += sum(video["bytes"] for video in result["video"].values())
        frames_written += row["frames"]
        print(f"{task} encode {row['episode_index'] + 1}/100 {Path(row['path']).name} "
              f"fps={fps} total_video_bytes={bytes_written}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".lerobot-") as temp:
        path = Path(temp) / "dataset"
        writer = LeRobotDataset.create(repo_id=f"fr3-local/{task}", root=path, fps=fps, features=features(cfg),
                                       robot_type="fr3", video_backend=cfg["video"]["backend"], vcodec="h264")
        for row in rows:
            save_staged(writer, stage / f"{row['episode_index']:03}", task, fps)
        writer.finalize()
        writer.meta.info["splits"] = {"train": "0:90", "validation": "90:100"}
        write_info(writer.meta.info, path)
        written_stats = json.loads((folder / "normalization_stats.json").read_text())
        write_stats({key: {name: np.array(value) for name, value in stats.items()}
                     for key, stats in written_stats.items()}, path)
        sample = LeRobotDataset(f"fr3-local/{task}", root=path, video_backend=cfg["video"]["backend"],
                                 tolerance_s=0.002)
        for i in (0, len(sample) - 1):
            frame = sample[i]
            assert all(tuple(frame[key].shape) == (3, *cfg["image_preprocessing"]["crop_hw"]) for key in IMAGE_KEYS)
            assert tuple(frame["action"].shape) == (8,)
        assert len(sample) == total_frames and sample.meta.total_episodes == 100
        info = {
            "task": task, "dataset_fingerprint": fingerprint, "episodes": 100, "frames": total_frames,
            "fps": fps, "timestamp_source_counts": dict(zip(
                *np.unique([row["result"]["clock"]["source"] for row in rows], return_counts=True), strict=True)),
            "video": cfg["video"], "video_preset": "veryfast", "video_bytes": bytes_written,
            "episode_videos": reports, "preprocessing_stage": "cropped_rgb", "normalization_source": "valid train rows",
        }
        info["timestamp_source_counts"] = {str(key): int(value) for key, value in info["timestamp_source_counts"].items()}
        atomic_json(folder / "conversion_report.json", info)
        path.replace(final)
    shutil.rmtree(stage)
    return info
