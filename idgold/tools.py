"""Locate external tools. ffmpeg / ffprobe come from IDGOLD_FFMPEG / IDGOLD_FFPROBE, then PATH, then imageio-ffmpeg."""
from __future__ import annotations

import os
import shutil


def ffmpeg_exe() -> str:
    explicit = os.environ.get("IDGOLD_FFMPEG")
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # optional extra: mouse-identity-gold[ffmpeg]
    except ImportError as error:
        raise RuntimeError("ffmpeg not found: install it (e.g. `brew install ffmpeg` / `apt install ffmpeg`), set IDGOLD_FFMPEG, or install the `ffmpeg` extra") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffprobe_exe() -> str:
    explicit = os.environ.get("IDGOLD_FFPROBE")
    if explicit:
        return explicit
    found = shutil.which("ffprobe")
    if found:
        return found
    raise RuntimeError("ffprobe not found: install ffmpeg (it ships ffprobe) or set IDGOLD_FFPROBE")
