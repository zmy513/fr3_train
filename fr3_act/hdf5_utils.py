"""HDF5 metadata and chunk ordering shared from the original FR3 loader."""
from datetime import datetime, timezone
import re
from zoneinfo import ZoneInfo

import numpy as np

IMAGE_KEYS = ("observations/rgb/top", "observations/rgb/side", "observations/rgb/wrist")
LOCAL_ZONE = ZoneInfo("Asia/Shanghai")
NAME_TIME = re.compile(r"(\d{8}_\d{6})")
TIME_KEYS = ("capture_start_time", "recording_start_time", "collection_start_time",
             "capture_timestamp", "start_timestamp", "start_time")


def parse_time(value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, (int, float, np.number)):
        epoch = float(value)
        while epoch >= 1e11:
            epoch /= 1000
        if epoch >= 946684800:
            return datetime.fromtimestamp(epoch, timezone.utc).astimezone(LOCAL_ZONE)
        raise ValueError("timestamp is not an absolute Unix time")
    match = NAME_TIME.search(str(value))
    if match:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=LOCAL_ZONE)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.astimezone(LOCAL_ZONE) if dt.tzinfo else dt.replace(tzinfo=LOCAL_ZONE)


def capture_time(path, attrs):
    for key in (*TIME_KEYS, "demo_id"):
        if key in attrs:
            try:
                return parse_time(attrs[key]), key
            except (ValueError, OverflowError, OSError):
                continue
    try:
        return parse_time(path.stem), "filename"
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime, LOCAL_ZONE), "mtime"


def parse_success(value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, (bool, np.bool_, int, np.integer)) and value in (0, 1):
        return bool(value)
    if str(value).lower() in ("true", "false"):
        return str(value).lower() == "true"
    return None


def chunks_in_disk_order(handle):
    blocks = []
    for stream, key in enumerate(IMAGE_KEYS):
        d = handle[key]
        if d.chunks is None or d.chunks[1:] != d.shape[1:]:
            blocks.extend((stream, first, min(first + 8, len(d))) for first in range(0, len(d), 8))
            continue
        for first in range(0, len(d), d.chunks[0]):
            info = d.id.get_chunk_info_by_coord((first,) + (0,) * (d.ndim - 1))
            if info.byte_offset is None:
                raise ValueError(f"{d.name} unallocated chunk at frame {first}")
            blocks.append((stream, first, min(first + d.chunks[0], len(d)), info.byte_offset))
    if all(len(block) == 4 for block in blocks):
        ordered = sorted(blocks, key=lambda block: block[3])
        if all([b[1] for b in ordered if b[0] == stream] == sorted(b[1] for b in ordered if b[0] == stream)
               for stream in range(len(IMAGE_KEYS))):
            blocks = ordered
    return [block[:3] for block in blocks]
