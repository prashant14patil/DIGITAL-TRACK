"""ffmpeg / ffprobe helpers for reading Stray Scanner rgb.mp4 (moved from the removed legacy ingest module)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class ToolMissing(RuntimeError):
    pass


def find_tool(name: str) -> str:
    """Path to ffmpeg/ffprobe: env DIGITALTRACK_FFMPEG / DIGITALTRACK_FFPROBE, else PATH."""
    override = os.environ.get(f"DIGITALTRACK_{name.upper()}")
    path = override or shutil.which(name)
    if not path or not Path(path).exists():
        raise ToolMissing(f"{name} not found on PATH (install FFmpeg, e.g. `winget install Gyan.FFmpeg`, or set "
                          f"DIGITALTRACK_{name.upper()}); see docs/licence_register.md before shipping a build")
    return path


def video_size(path: str | Path) -> tuple[int, int]:
    """(width, height) of the first video stream, from ffprobe."""
    out = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-print_format", "json", str(path)],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe could not read {Path(path).name}: {out.stderr.strip()[:300]}")
    s = json.loads(out.stdout or "{}").get("streams") or []
    if not s:
        raise RuntimeError(f"{Path(path).name} has no video stream")
    return int(s[0]["width"]), int(s[0]["height"])
