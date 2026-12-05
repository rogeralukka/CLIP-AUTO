"""2-fps frame sampler for M2 Sight Engine.

Extracts 2-fps JPEG frames once via ffmpeg (hardware/multi-threaded decode) so all
downstream sequential stages (S1 Faces, S2 RT-DETR, S3 TransNetV2, S4 RapidOCR)
read only needed frames without decoding the full video 4 times or bloating RAM.
"""
from __future__ import annotations

import glob
import logging
import os
import subprocess
from typing import List, Optional, Tuple

import cv2

logger = logging.getLogger("clipper.sight.frames")


def has_video_stream(media_path: str) -> bool:
    """Return True if `media_path` contains at least one video stream."""
    if not media_path or not os.path.isfile(media_path):
        return False
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                media_path,
            ],
            capture_output=True, text=True, timeout=5,
        )
        return "video" in (out.stdout or "").lower()
    except Exception:
        return False


def extract_frames_2fps(
    video_path: str,
    cache_dir: str,
    fps: float = 2.0,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    force: bool = False,
) -> Tuple[List[str], float]:
    """Extract frames at `fps` into `cache_dir` as JPEGs.

    Returns (sorted_frame_paths, actual_fps).
    Reuses existing extracted JPEGs in `cache_dir` unless `force=True`.
    """
    os.makedirs(cache_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(cache_dir, "f_*.jpg")))
    if existing and not force:
        logger.info(f"Reusing {len(existing)} cached {fps:g}-fps frames from {cache_dir}")
        return existing, fps

    for p in existing:
        try:
            os.remove(p)
        except OSError:
            pass

    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    if start_s is not None and start_s > 0:
        cmd.extend(["-ss", str(start_s)])
    if end_s is not None:
        dur = end_s - (start_s or 0.0)
        if dur > 0:
            cmd.extend(["-t", str(dur)])
    out_pattern = os.path.join(cache_dir, "f_%06d.jpg")
    cmd.extend([
        "-i", video_path,
        "-vf", f"fps={fps:g}",
        "-q:v", "4",
        out_pattern,
    ])
    logger.info(f"Extracting {fps:g} fps frames from {video_path} -> {cache_dir}...")
    subprocess.run(cmd, check=True)

    paths = sorted(glob.glob(os.path.join(cache_dir, "f_*.jpg")))
    if not paths:
        # Fallback to OpenCV if ffmpeg produced nothing on synthetic inputs
        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / max(fps, 0.1))))
        idx = 0
        out_i = 1
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                p = os.path.join(cache_dir, f"f_{out_i:06d}.jpg")
                cv2.imwrite(p, frame)
                paths.append(p)
                out_i += 1
            idx += 1
        cap.release()
    logger.info(f"Extracted {len(paths)} frames at {fps:g} fps.")
    return paths, fps
