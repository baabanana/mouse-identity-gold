"""Read-only loaders for one record directory (see docs/formats.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = "unknown"
TRACK_COLUMNS = ["frame_id", "track_id", "cx", "cy", "w", "h"]


def roster_tags(record_dir: Path) -> frozenset[str]:
    """Card ids on the record's mouse list (record.json `mice[].card_id`)."""
    record = json.loads((Path(record_dir) / "record.json").read_text(encoding="utf-8"))
    return frozenset(str(mouse["card_id"]) for mouse in record.get("mice", []) if mouse.get("card_id"))


def valid_tags(record_dir: Path, allow: frozenset[str] | None = None, exclude: frozenset[str] = frozenset()) -> frozenset[str]:
    """Tags that may label a mouse: roster, optionally intersected with an allow list, minus excluded (e.g. mis-registered) cards."""
    tags = roster_tags(record_dir)
    if allow is not None:
        tags = tags & allow
    return tags - exclude


def load_frames(hour_dir: Path) -> pd.DataFrame:
    frames = pd.read_csv(Path(hour_dir) / "frames.csv", usecols=["frame_id", "time"])
    return frames.sort_values("time").reset_index(drop=True)


def select_window(frames: pd.DataFrame, n_frames: int, skip: int = 0) -> pd.DataFrame:
    """`n_frames` consecutive frames (in time order) after skipping `skip` frames from the start of the hour."""
    window = frames.iloc[skip : skip + n_frames].reset_index(drop=True)
    if window.empty:
        raise ValueError("empty frame window")
    return window


def load_visual_tracks(hour_dir: Path, f0: int, f1: int) -> pd.DataFrame:
    """Tracker boxes in [f0, f1]. The file may be a leading slice of the full table as long as it covers f1."""
    tracks = pd.read_csv(Path(hour_dir) / "visual_tracks.csv", usecols=TRACK_COLUMNS)
    if tracks["frame_id"].max() < f1:
        raise ValueError(f"visual_tracks.csv ends at frame {tracks['frame_id'].max()}, before the window end {f1}")
    return tracks[(tracks["frame_id"] >= f0) & (tracks["frame_id"] <= f1)].copy()


def load_identity(hour_dir: Path, f0: int, f1: int) -> pd.DataFrame | None:
    """Identity layer (`tracks.csv`: frame_id, track_id, mouse_id) in [f0, f1], or None when the file is absent."""
    path = Path(hour_dir) / "tracks.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, usecols=["frame_id", "track_id", "mouse_id"], dtype={"mouse_id": str})
    if table["frame_id"].max() < f1:
        raise ValueError(f"tracks.csv ends at frame {table['frame_id'].max()}, before the window end {f1}")
    table = table[(table["frame_id"] >= f0) & (table["frame_id"] <= f1)].copy()
    table["mouse_id"] = table["mouse_id"].fillna(UNKNOWN).astype(str)
    return table[["frame_id", "track_id", "mouse_id"]]


def load_reads(hour_dir: Path, tags: frozenset[str]) -> pd.DataFrame:
    """Parsed reads of labellable tags, with a stable per-hour read id."""
    reads = pd.read_csv(
        Path(hour_dir) / "rfid.csv",
        usecols=["time", "tag", "x", "y", "reader", "parse_status"],
        dtype={"tag": str, "reader": str, "parse_status": str},
    )
    reads = reads[(reads["parse_status"] == "ok") & reads["tag"].isin(tags)].copy()
    reads = reads.drop(columns="parse_status").sort_values("time").reset_index(drop=True)
    reads["read_id"] = np.arange(len(reads))
    return reads


def nearest_frame(table: pd.DataFrame, frames: pd.DataFrame, time_column: str, lag: float = 0.0) -> pd.DataFrame:
    """Attach the nearest frame within 100 ms (after shifting the time by `lag`); rows without one are dropped."""
    shifted = table.assign(match_time=table[time_column] + lag).sort_values("match_time")
    return pd.merge_asof(
        shifted,
        frames.rename(columns={"time": "frame_time"}),
        left_on="match_time",
        right_on="frame_time",
        direction="nearest",
        tolerance=0.1,
    ).dropna(subset=["frame_id"])
