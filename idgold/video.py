"""Decode frames of a record by frame id, checking each video file against the manifest sha256 once."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


class Video:
    """Random access to frames by `frame_id` (frames.csv gives the chunk and the index inside it)."""

    def __init__(self, record_dir: Path, hour: str):
        self.hour_dir = Path(record_dir) / hour
        self.frames = pd.read_csv(self.hour_dir / "frames.csv", usecols=["frame_id", "time", "chunk_index", "chunk_frame_index"]).set_index("frame_id")
        self.manifest = pd.read_csv(Path(record_dir) / "manifest.csv", usecols=["chunk_index", "video", "video_sha256"])
        self.capture, self.chunk, self.position = None, None, None
        self.checks: dict[str, str] = {}

    def _open(self, chunk: int) -> None:
        if chunk == self.chunk:
            return
        if self.capture is not None:
            self.capture.release()
        for _, entry in self.manifest[self.manifest["chunk_index"] == chunk].iterrows():
            if not isinstance(entry["video"], str):
                continue
            path = self.hour_dir / "video" / entry["video"]
            if path.exists():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.checks[path.name] = "ok" if digest == entry["video_sha256"] else "MISMATCH"
                self.capture, self.chunk, self.position = cv2.VideoCapture(str(path)), chunk, None
                return
        raise FileNotFoundError(f"no video file for chunk {chunk} under {self.hour_dir / 'video'}")

    def read(self, frame_id: int) -> np.ndarray:
        """Decode one frame; sequential requests avoid seeking."""
        row = self.frames.loc[frame_id]
        chunk, index = int(row["chunk_index"]), int(row["chunk_frame_index"])
        self._open(chunk)
        if self.position != index:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.capture.read()
        if not ok:
            raise RuntimeError(f"cannot decode frame {frame_id}")
        self.position = index + 1
        return image

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture, self.chunk = None, None
