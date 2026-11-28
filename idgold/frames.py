"""Per-frame boxes of every clip (for the colour overlay) and the boxes on the first / last frame (for the stills).

Coordinates are in the clip's 640 px crop. `frames.js` holds, for each question, the boxes of the group's
tracks on every real frame of the clip (held frames excluded), the start letters with the frame up to which
they are shown, and the end numbers with the frame from which they are shown.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .fileio import new_dir, read_json, write_js, write_json
from .geometry import CLIP_SIZE, CROP_PAD, FRAME_SIZE, MIN_CROP, crop_of, rows_by_frame


def overlay_frames(questions: list[dict], tracks: pd.DataFrame, known: np.ndarray, size: int = CLIP_SIZE, frame_size: int = FRAME_SIZE) -> tuple[dict, int]:
    by_frame = rows_by_frame(tracks)
    result, total_boxes = {}, 0
    for question in questions:
        x0, y0, side = crop_of(question, by_frame, MIN_CROP, CROP_PAD, frame_size)
        scale = size / side
        window = known[(known >= question["lo"]) & (known <= question["hi"])]
        wanted = sorted(set(question["group"]) | {i["track"] for i in question["in"] + question["out"]})
        index = {track: i for i, track in enumerate(wanted)}
        frames = []
        for frame in window:
            flat = []
            for row in by_frame.get(int(frame), ()):
                if row.track_id in index:
                    flat += [index[row.track_id], int(round((row.cx - row.w / 2 - x0) * scale)), int(round((row.cy - row.h / 2 - y0) * scale)), int(round(row.w * scale)), int(round(row.h * scale))]
                    total_boxes += 1
            frames.append(flat)

        def position(frame: int) -> int:
            return int(np.clip(np.searchsorted(window, frame), 0, len(window) - 1))

        result[question["id"]] = {
            "in": [{"label": i["label"], "t": index[i["track"]], "to": position(i["to"])} for i in question["in"]],
            "out": [{"label": i["label"], "t": index[i["track"]], "from": position(i["from"])} for i in question["out"]],
            "f": frames,
        }
    return result, total_boxes


def still_boxes(questions: list[dict], tracks: pd.DataFrame, size: int = CLIP_SIZE, frame_size: int = FRAME_SIZE) -> tuple[dict, int]:
    """Box of each start letter nearest the first frame and of each end number nearest the last frame."""
    tracks = tracks.sort_values("frame_id", kind="stable")
    by_frame = rows_by_frame(tracks)
    columns = {int(t): (g["frame_id"].to_numpy(), g[["cx", "cy", "w", "h"]].to_numpy()) for t, g in tracks.groupby("track_id")}

    def box(track: int, target: int, low: int, high: int, crop: tuple[int, int, int]) -> list[int] | None:
        frames, values = columns[track]
        inside = np.flatnonzero((frames >= low) & (frames <= high))
        if len(inside) == 0:
            return None
        nearest = inside[np.argmin(np.abs(frames[inside] - target))]
        cx, cy, w, h = values[nearest]
        x0, y0, side = crop
        scale = size / side
        return [int(round((cx - w / 2 - x0) * scale)), int(round((cy - h / 2 - y0) * scale)), int(round(w * scale)), int(round(h * scale))]

    result, missing = {}, 0
    for question in questions:
        crop = crop_of(question, by_frame, MIN_CROP, CROP_PAD, frame_size)
        low, high = question["lo"], question["hi"]
        entry = {
            "in": [{"label": i["label"], "box": box(i["track"], low, low, high, crop)} for i in question["in"]],
            "out": [{"label": i["label"], "box": box(i["track"], high, low, high, crop)} for i in question["out"]],
        }
        missing += sum(item["box"] is None for side in entry.values() for item in side)
        result[question["id"]] = entry
    return result, missing


def run(args: argparse.Namespace) -> int:
    key = read_json(Path(args.questions) / "questions_key.json")
    tracks = pd.read_csv(Path(args.segments) / "tracks_window.csv")
    known = np.sort(pd.read_csv(Path(args.segments) / "frames_window.csv")["frame_id"].to_numpy())
    overlay, total = overlay_frames(key["questions"], tracks, known, args.size, args.frame_size)
    stills, missing = still_boxes(key["questions"], tracks, args.size, args.frame_size)
    out = new_dir(Path(args.out))
    write_js(out / "frames.js", "GOLD_FRAMES", overlay, compact=True)
    write_json(out / "boxes.json", stills)
    summary = {"questions": len(overlay), "boxes": total, "missing_still_boxes": missing, "frames_js_mb": round((out / "frames.js").stat().st_size / 1e6, 1)}
    write_json(out / "summary.json", summary, indent=1)
    print(summary, flush=True)
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("frames", help="per-frame boxes for the colour overlay and the stills", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--size", type=int, default=CLIP_SIZE)
    p.add_argument("--frame-size", type=int, default=FRAME_SIZE)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run)
