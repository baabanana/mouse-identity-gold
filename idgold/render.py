"""Render one clip per question (H.264, 640 x 640, 30 fps).

The crop is the square around the question's group. During the label windows the start boxes show their
letters and the end boxes their numbers, in colour, with a black START / END bar; in between boxes are thin
white (this group) or grey (other mice). The first frame is held for `freeze` extra frames and the last
frame for `freeze` frames. `data.js` lists the clips for the page without any track ids.

With `--no-labels` the clips carry no letters, numbers or colours at all: every box stays thin white / grey for the
whole clip and only the START / END bar marks the label windows; the check page draws the letters, numbers and
colours itself (it does in every mode, including blind mode). The default output does not change.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .fileio import new_dir, read_json, write_js, write_json
from .geometry import CLIP_SIZE, CROP_PAD, FRAME_SIZE, MIN_CROP, crop_of, rows_by_frame
from .questions import bgr_to_hex
from .tools import ffmpeg_exe
from .video import Video

FPS = 30
DEFAULTS = {"freeze": 12, "crop_pad": CROP_PAD, "min_crop": MIN_CROP, "size": CLIP_SIZE, "crf": 27, "frame_size": FRAME_SIZE}


def render(question: dict, by_frame: dict, video: Video, config: dict, path: Path, ffmpeg: str) -> int:
    """Write one clip; return the number of frames written (including the held frames)."""
    low, high = question["lo"], question["hi"]
    group = set(question["group"])
    x0, y0, side = crop_of(question, by_frame, config["min_crop"], config["crop_pad"], config["frame_size"])
    size = config["size"]
    scale = size / side
    command = [ffmpeg, "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(config["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    stamped = question["in"] + question["out"]
    labels = config.get("labels", True)
    known = video.frames.index
    rendered, written = None, 0
    try:
        for position, frame in enumerate(known[(known >= low) & (known <= high)]):
            frame = int(frame)
            image = cv2.resize(video.read(frame)[y0 : y0 + side, x0 : x0 + side], (size, size), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
            stage = ""
            for row in by_frame.get(frame, ()):
                colour, label, thick = (130, 130, 130), "", 1
                if row.track_id in group:
                    colour = (255, 255, 255)
                for item in stamped:
                    if item["track"] == row.track_id and item["from"] <= frame <= item["to"]:
                        if labels:
                            colour, label, thick = tuple(item["colour"]), item["label"], 2
                        stage = "START" if item in question["in"] else "END"
                top = (int((row.cx - row.w / 2 - x0) * scale), int((row.cy - row.h / 2 - y0) * scale))
                bottom = (int((row.cx + row.w / 2 - x0) * scale), int((row.cy + row.h / 2 - y0) * scale))
                cv2.rectangle(image, top, bottom, colour, thick)
                if label:
                    anchor = (max(2, top[0]), max(20, top[1] - 5))
                    cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5)
                    cv2.putText(image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2)
            if stage:
                cv2.rectangle(image, (0, 0), (size, 24), (0, 0, 0), -1)
                cv2.putText(image, stage, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            repeats = config["freeze"] + 1 if position == 0 else 1
            for _ in range(repeats):
                encoder.stdin.write(image.tobytes())
                written += 1
            rendered = image
        if rendered is None:
            raise ValueError(f"{question['id']}: no video frames in {low}-{high}")
        for _ in range(config["freeze"]):
            encoder.stdin.write(rendered.tobytes())
            written += 1
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed for {question['id']}")
    return written


STATE: dict = {}


def _start_worker(segments: str, record: str, hour: str, clips: str, config: dict, ffmpeg: str) -> None:
    tracks = pd.read_csv(Path(segments) / "tracks_window.csv")
    STATE.update(by_frame=rows_by_frame(tracks), video=Video(Path(record), hour), clips=Path(clips), config=config, ffmpeg=ffmpeg)


def _render_batch(batch: list[dict]) -> tuple[dict, dict, str]:
    frames: dict[str, int] = {}
    try:
        for question in batch:
            frames[question["id"]] = render(question, STATE["by_frame"], STATE["video"], STATE["config"], STATE["clips"] / f"{question['id']}.mp4", STATE["ffmpeg"])
        return frames, dict(STATE["video"].checks), ""
    except Exception as exc:  # reported in metrics.json; the clip set is then incomplete and `done` is not written
        return frames, dict(STATE["video"].checks), f"{type(exc).__name__}: {exc}"


def page_entry(question: dict, frames: int) -> dict:
    return {
        "id": question["id"],
        "clip": f"clips/{question['id']}.mp4",
        "seconds": round(frames / FPS, 2),
        "in": [{"label": i["label"], "colour": bgr_to_hex(i["colour"])} for i in question["in"]],
        "out": [{"label": i["label"], "colour": bgr_to_hex(i["colour"])} for i in question["out"]],
    }


def run(args: argparse.Namespace) -> int:
    key = read_json(Path(args.questions) / "questions_key.json")
    questions = key["questions"]
    if args.only:
        wanted = set(Path(args.only).read_text(encoding="utf-8").split())
        questions = [q for q in questions if q["id"] in wanted]
    segments = read_json(Path(args.segments) / "segments.json")
    hour = segments["hour"]
    config = {"freeze": args.freeze, "crop_pad": args.crop_pad, "min_crop": args.min_crop, "size": args.size, "crf": args.crf, "frame_size": args.frame_size}
    if getattr(args, "no_labels", False):
        config["labels"] = False                   # only then: default renders keep the archived config / metrics
    out = new_dir(Path(args.out))
    clips = out / "clips"
    clips.mkdir()
    ffmpeg = ffmpeg_exe()
    batches = [questions[i : i + args.batch] for i in range(0, len(questions), args.batch)]
    initargs = (str(args.segments), str(args.record), hour, str(clips), config, ffmpeg)
    frames, checks, errors = {}, {}, []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start_worker, initargs=initargs) as pool:
        for done, (rendered, seen, error) in enumerate(pool.map(_render_batch, batches), start=1):
            frames.update(rendered)
            checks.update(seen)
            if error:
                errors.append(error)
            if done % 10 == 0 or done == len(batches):
                print(f"batches {done}/{len(batches)} clips {len(frames)}", flush=True)
    page = [page_entry(q, frames[q["id"]]) for q in questions if q["id"] in frames]
    write_js(out / "data.js", "GOLD", {"meta": key["meta"], "questions": page})
    sizes = Counter((len(q["in"]), len(q["out"])) for q in questions)
    summary = {
        "questions": len(questions),
        "rendered": len(page),
        "errors": errors[:10],
        "by_kind": dict(Counter(q["kind"] for q in questions)),
        "skipped": key.get("skipped", {}),
        "in_out_sizes": {f"{a}->{b}": n for (a, b), n in sizes.most_common(16)},
        "max_group": max((len(q["group"]) for q in questions), default=0),
        "total_clip_seconds": round(sum(p["seconds"] for p in page), 1),
        "clips_mb": round(sum(p.stat().st_size for p in clips.glob("*.mp4")) / 1e6, 1),
        "videos_checked": len(checks),
        "video_mismatch": sum(v != "ok" for v in checks.values()),
        "config": config,
    }
    write_json(out / "metrics.json", summary, indent=1)
    print(summary, flush=True)
    complete = not errors and len(page) == len(questions) and summary["video_mismatch"] == 0
    if complete:
        (out / "done").write_text("ok\n", encoding="utf-8")
    return 0 if complete else 1


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("render", help="render one clip per question", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", type=Path, required=True, help="record directory (manifest.csv, <hour>/frames.csv, <hour>/video/)")
    p.add_argument("--segments", type=Path, required=True, help="output directory of `idgold segment`")
    p.add_argument("--questions", type=Path, required=True, help="output directory of `idgold questions`")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", type=Path, help="file with question ids to render (default: all)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    p.add_argument("--batch", type=int, default=10, help="questions per worker task")
    p.add_argument("--freeze", type=int, default=DEFAULTS["freeze"])
    p.add_argument("--crop-pad", type=int, default=DEFAULTS["crop_pad"])
    p.add_argument("--min-crop", type=int, default=DEFAULTS["min_crop"])
    p.add_argument("--size", type=int, default=DEFAULTS["size"])
    p.add_argument("--crf", type=int, default=DEFAULTS["crf"])
    p.add_argument("--frame-size", type=int, default=DEFAULTS["frame_size"])
    p.add_argument("--no-labels", action="store_true", help="no letters, numbers or colours in the clips (thin white / grey boxes and the START / END bar only); the check page draws them")
    p.set_defaults(func=run)
