"""A small synthetic record for the tests: scripted tracks, identities, RFID reads, regions and (optionally) video.

Timeline (30 fps, frames 1000..1299 = 10 s, two 150-frame video chunks):
- tracks 1 and 2 walk towards each other, sit side by side for frames 1100-1129 and walk apart; their box
  edges are within 8 px from frame 1076 to 1143 (one contact event);
  the identity layer swaps their labels after the contact (an identity error the metrics must find);
- track 3 stops at frame 1180; track 4 starts 20 frames later 30 px away (a gap event = track break);
- track 5 exists only for frames 1040-1079, far from everyone (appear + disappear events);
- track 6 sits in the feeding area the whole time, alone (no events, one segment).
RFID: tag T01 is read next to track 1 at second 0, T03 next to track 3 at second 5, T06 next to track 6 at seconds 2 and 8;
an unknown tag XXXX is ignored; T99 is on the roster but never read.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

F0, N = 1000, 300
T0 = 1_700_000_000.0
SIZE = 1024
TAGS = {1: "T01", 2: "T02", 3: "T03", 4: "T03", 5: "unknown", 6: "T06"}


def positions() -> list[dict]:
    rows = []
    for k in range(N):
        f = F0 + k
        # tracks 1 and 2: approach along x, touch 1100-1129, separate
        if f < 1100:
            x1, x2 = 300 + (f - F0) * 1.0, 500 - (f - F0) * 1.0
        elif f < 1130:
            x1, x2 = 390, 410
        else:
            x1, x2 = 390 - (f - 1129) * 1.0, 410 + (f - 1129) * 1.0
        rows.append({"frame_id": f, "track_id": 1, "cx": x1, "cy": 300, "w": 40, "h": 20})
        rows.append({"frame_id": f, "track_id": 2, "cx": x2, "cy": 300, "w": 40, "h": 20})
        if f <= 1180:
            rows.append({"frame_id": f, "track_id": 3, "cx": 700, "cy": 700 + (f - F0) * 0.2, "w": 40, "h": 20})
        if f >= 1200:
            rows.append({"frame_id": f, "track_id": 4, "cx": 730, "cy": 740, "w": 40, "h": 20})
        if 1040 <= f <= 1079:
            rows.append({"frame_id": f, "track_id": 5, "cx": 900, "cy": 100, "w": 40, "h": 20})
        rows.append({"frame_id": f, "track_id": 6, "cx": 120, "cy": 900, "w": 40, "h": 20})
    table = pd.DataFrame(rows)
    table[["cx", "cy", "w", "h"]] = table[["cx", "cy", "w", "h"]].round().astype(int)
    return table


def identities(tracks: pd.DataFrame) -> pd.DataFrame:
    ids = tracks[["frame_id", "track_id"]].copy()
    ids["mouse_id"] = ids["track_id"].map(TAGS)
    after = ids["frame_id"] >= 1130
    ids.loc[after & (ids["track_id"] == 1), "mouse_id"] = "T02"  # labels swapped after the contact
    ids.loc[after & (ids["track_id"] == 2), "mouse_id"] = "T01"
    return ids


def reads() -> pd.DataFrame:
    rows = []
    for tag, x, y, second in (("T01", 330, 300, 0), ("T03", 700, 760, 5), ("T06", 120, 905, 2), ("T06", 125, 900, 8)):
        for i in range(6):
            rows.append({"time": T0 + second + 0.2 + 0.1 * i, "tag": tag, "number": "", "row": 1, "column": 1, "x": x, "y": y, "reader": f"r{tag}", "duplicate": "", "parse_status": "ok"})
    rows.append({"time": T0 + 1.5, "tag": "XXXX", "number": "", "row": 1, "column": 1, "x": 0, "y": 0, "reader": "rX", "duplicate": "", "parse_status": "ok"})
    return pd.DataFrame(rows)


def make_record(root: Path, video: bool = False, hour: str = "2026-01-01_10h") -> Path:
    record = Path(root) / "rec_synth"
    hour_dir = record / hour
    (hour_dir / "video").mkdir(parents=True)
    (record / "arena").mkdir()
    (record / "record.json").write_text(json.dumps({"record_id": "rec_synth", "mice": [{"alias": f"M{i}", "card_id": t} for i, t in enumerate(["T01", "T02", "T03", "T06", "T99"])]}), encoding="utf-8")
    regions = {"content": {"regions": [
        {"name": "摄食区", "shape": "rect", "rect": {"x": 60, "y": 860, "w": 120, "h": 80}},
        {"name": "maze 1", "shape": "polygon", "points": [[250, 250], [550, 250], [550, 350], [250, 350]]},
        {"name": "nest", "shape": "circle", "circle": {"cx": 900, "cy": 100, "r": 60}},
    ]}}
    (record / "arena" / "regions.json").write_text(json.dumps(regions, ensure_ascii=False), encoding="utf-8")
    frames = pd.DataFrame({"frame_id": np.arange(F0, F0 + N), "time": T0 + np.arange(N) / 30.0})
    frames["mono"] = frames["time"] - T0
    frames["chunk_index"] = np.where(np.arange(N) < 150, 7, 8)
    frames["chunk_frame_index"] = np.arange(N) % 150
    frames["encoded"] = 1
    frames.to_csv(hour_dir / "frames.csv", index=False)
    tracks = positions()
    tracks.assign(detection_id=0)[["frame_id", "track_id", "detection_id", "cx", "cy", "w", "h"]].to_csv(hour_dir / "visual_tracks.csv", index=False)
    ids = identities(tracks)
    full = tracks.merge(ids, on=["frame_id", "track_id"])
    full["time"] = T0 + (full["frame_id"] - F0) / 30.0
    full["mouse"] = full["mouse_id"]
    full["identity_confidence"] = np.where(full["mouse_id"] == "unknown", 0.0, 1.0)
    full[["frame_id", "time", "mouse_id", "mouse", "track_id", "identity_confidence", "cx", "cy", "w", "h"]].to_csv(hour_dir / "tracks.csv", index=False)
    reads().to_csv(hour_dir / "rfid.csv", index=False)
    manifest = []
    for chunk in (7, 8):
        name = f"raw_{chunk:06d}_{int(T0)}.mp4"
        digest = ""
        if video:
            path = hour_dir / "video" / name
            write_video(path, tracks, frames[frames["chunk_index"] == chunk]["frame_id"].to_numpy())
            import hashlib

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.append({"chunk_index": chunk, "hour": hour, "video": name, "video_sha256": digest})
    pd.DataFrame(manifest).to_csv(record / "manifest.csv", index=False)
    return record


def write_video(path: Path, tracks: pd.DataFrame, frame_ids: np.ndarray, size: int = SIZE) -> None:
    from idgold.tools import ffmpeg_exe

    command = [ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size}x{size}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p", str(path)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    by_frame = {f: g for f, g in tracks.groupby("frame_id")}
    for f in frame_ids:
        image = np.full((size, size), 40, dtype=np.uint8)
        for row in by_frame.get(int(f), pd.DataFrame()).itertuples(index=False):
            image[int(row.cy - row.h / 2) : int(row.cy + row.h / 2), int(row.cx - row.w / 2) : int(row.cx + row.w / 2)] = 220
        encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg failed")
