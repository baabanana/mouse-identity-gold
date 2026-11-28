"""`idgold coverage`: which stretches of the window are answered, from 0:00 on (docs/0003).

A question is answered when a person confirmed it or it was answered from RFID; marked wrong is not answered. A moment
is covered when no unanswered question's window (frames `lo`..`hi` as seconds from the window's first frame) contains
it. Two scopes: every question, and the important questions only (the page's rule, as in the overview), where
unimportant questions do not block. Output: how far from 0:00 everything is answered and which question stops it, and
the longest covered stretches.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from . import state as progress
from .fileio import read_js, read_json

FPS = 30.0


def parse_time(text: str) -> float:
    """Seconds from "75", "75.5", "1:15" or "1:15.5"."""
    text = str(text).strip()
    match = re.fullmatch(r"(?:(\d+):)?(\d+(?:\.\d+)?)", text)
    if not match:
        raise ValueError(f"not a time: {text!r} (seconds, or m:ss)")
    minutes, seconds = match.groups()
    if minutes is not None and float(seconds) >= 60:
        raise ValueError(f"not a time: {text!r} (seconds of m:ss must be below 60)")
    return (int(minutes) * 60 if minutes else 0) + float(seconds)


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def frame_times(frames_csv: Path | None) -> dict[int, float]:
    if frames_csv is None or not Path(frames_csv).exists():
        return {}
    frames = pd.read_csv(frames_csv)
    return dict(zip(frames["frame_id"].astype(int), frames["time"].astype(float)))


def question_times(questions: list[dict], meta: dict, times: dict[int, float]) -> dict[str, tuple[float, float]]:
    """qid -> (start, end) in seconds from the window's first frame (frame times when known, else 30 fps)."""
    f0 = int(meta.get("f0", min((int(q["lo"]) for q in questions), default=0)))

    def t(frame: int) -> float:
        if times and int(frame) in times and f0 in times:
            return times[int(frame)] - times[f0]
        return (int(frame) - f0) / FPS

    return {q["id"]: (round(t(int(q["lo"])), 3), round(t(int(q["hi"])), 3)) for q in questions}


def default_frames(questions_path: Path) -> Path | None:
    """The window's frames_window.csv next to the questions (W/questions/.. -> W/segments/)."""
    guess = Path(questions_path).resolve().parent.parent / "segments" / "frames_window.csv"
    return guess if guess.exists() else None


def answered(record: Any) -> bool:
    return isinstance(record, dict) and (record.get("confirmed") is True or progress.is_rfid(record))


def important_ids(page_questions: list[dict]) -> set[str]:
    """Important questions by the page's rule (flags shown on the page that count as important), as in the overview."""
    has_model = any("model" in q for q in page_questions)
    has_review = any("verify" in q for q in page_questions)
    out = set()
    for q in page_questions:
        flags = [f for f in q.get("flags") or [] if f in progress.FLAGS and (has_model if f in progress.MODEL_FLAGS else has_review if f in progress.REVIEW_FLAGS else True)]
        if any(progress.FLAGS[f][1] for f in flags):
            out.add(q["id"])
    return out


def covered(spans: dict[str, tuple[float, float]], open_ids: list[str], end: float) -> list[tuple[float, float]]:
    """Maximal stretches of [0, end] not inside the window of any open question."""
    blocks = sorted(spans[q] for q in open_ids)
    out, cur = [], 0.0
    for lo, hi in blocks:
        if lo > cur:
            out.append((cur, min(lo, end)))
        cur = max(cur, hi)
        if cur >= end:
            break
    if cur < end:
        out.append((cur, end))
    return [(a, b) for a, b in out if b > a]


def scope_result(name: str, ids: list[str], spans: dict, answers: dict, end: float, top: int) -> dict:
    open_ids = [q for q in ids if not answered(answers.get(q))]
    stretches = covered(spans, open_ids, end)
    first_open = min(open_ids, key=lambda q: spans[q], default=None)
    from_start = stretches[0][1] if stretches and stretches[0][0] == 0 else 0.0
    longest = sorted(stretches, key=lambda s: s[0] - s[1])[:top]
    return {
        "scope": name, "questions": len(ids), "answered": len(ids) - len(open_ids),
        "from_start": {"to": round(from_start, 1), "text": f"0:00–{mmss(from_start)}",
                       "stopped_by": {"id": first_open, "from": round(spans[first_open][0], 1), "status": "open"} if first_open else None},
        "longest": [{"from": round(a, 1), "to": round(b, 1), "seconds": round(b - a, 1), "text": f"{mmss(a)}–{mmss(b)}"} for a, b in longest],
    }


def compute(key_questions: list[dict], meta: dict, page_questions: list[dict], snapshot: dict | None, times: dict[int, float], top: int = 5) -> dict:
    spans = question_times(key_questions, meta, times)
    answers = ((snapshot or {}).get("state") or {}).get("answers") or {}
    ids = [q["id"] for q in page_questions if q["id"] in spans]
    f1 = meta.get("f1")
    end = max([s[1] for s in spans.values()] + ([question_times([{"id": "_", "lo": f1, "hi": f1}], meta, times)["_"][1]] if f1 is not None else []))
    important = important_ids(page_questions)
    out = {
        "answered_means": "confirmed by a person, or answered from RFID (verdict rfid); marked wrong is not answered",
        "window_seconds": round(end, 1),
        "scopes": [scope_result("all", ids, spans, answers, end, top), scope_result("important", [q for q in ids if q in important], spans, answers, end, top)],
    }
    for scope in out["scopes"]:
        stop = scope["from_start"]["stopped_by"]
        if stop:
            record = answers.get(stop["id"])
            stop["status"] = progress.status_of(record)
    return out


def run(args: argparse.Namespace) -> int:
    key_doc = read_json(args.questions)
    page = read_js(Path(args.page) / "data.js")
    snapshot = progress.load_any(args.state) if Path(args.state).exists() else None
    if snapshot is not None:
        progress.check_key(snapshot, page["meta"])
    times = frame_times(args.frames or default_frames(args.questions))
    result = compute(key_doc["questions"], key_doc.get("meta", {}), page["questions"], snapshot, times, args.top)
    result["state_file"] = {"path": str(args.state), "rev": (snapshot or {}).get("rev"), "savedAt": (snapshot or {}).get("savedAt")}
    result["times"] = "frame times" if times else "30 fps"
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"state rev {result['state_file']['rev']} ({result['state_file']['savedAt']}); answered = confirmed or rfid; window {mmss(result['window_seconds'])}")
    for scope in result["scopes"]:
        name = {"all": "全部题", "important": "只算重点段"}[scope["scope"]]
        stop = scope["from_start"]["stopped_by"]
        print(f"{name}: {scope['answered']}/{scope['questions']} answered; from 0:00 answered through {scope['from_start']['text']}"
              + (f", stopped by {stop['id']} ({stop['status']}) starting {mmss(stop['from'])}" if stop else ", nothing open"))
        print("   longest: " + "; ".join(f"{s['text']} ({s['seconds']:.1f} s)" for s in scope["longest"]))
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("coverage", help="which stretches of the window are answered from 0:00 on", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", required=True, type=Path, help="questions_key.json (frames of each question)")
    parser.add_argument("--page", required=True, type=Path, help="page directory (data.js: order and flags)")
    parser.add_argument("--state", required=True, type=Path, help="progress file (state.json)")
    parser.add_argument("--frames", type=Path, help="frames_window.csv (default: ../segments/frames_window.csv next to the questions; else 30 fps)")
    parser.add_argument("--top", type=int, default=5, help="how many of the longest stretches (default 5)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.set_defaults(func=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idgold")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["coverage", *(sys.argv[1:] if argv is None else argv)])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
