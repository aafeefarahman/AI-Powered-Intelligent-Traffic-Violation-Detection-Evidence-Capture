"""Shared video formatting and H.264 re-encoding helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from core.config import get_ffmpeg_exe


def format_video_timestamp(seconds: float) -> str:
    """Format elapsed video seconds as HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def reencode_to_h264(raw_path: Path, out_path: Path, remove_raw: bool = True) -> Path:
    """Re-encode an OpenCV MP4 file to browser-playable H.264 (yuv420p + faststart)."""
    ffmpeg_exe = get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"ffmpeg H.264 re-encoding failed (code={proc.returncode}): {proc.stderr[-500:]}"
        )
    if remove_raw and raw_path.exists() and raw_path != out_path:
        raw_path.unlink(missing_ok=True)
    return out_path
