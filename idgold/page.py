"""Build the check page: clip list + first-pass answers (optional) + boxes + scene flags.

Writes `index.html`, `data.js` (window.GOLD), `frames.js` (window.GOLD_FRAMES) and a `clips` link to the
rendered clips. Without model answers the page has no pre-fill and the person answers every letter.

Flags per question: `no_model`; `unclear` (the model said unclear somewhere); the model's confidence
`high|medium|low`; `tracker` (the model's answer differs from the tracker's continuity); `food` (feeding
area). With `--legacy-review` (results of the retired review round) also `verify_*` and `still_unsure`.
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
from collections import Counter
from pathlib import Path

from . import legacy
from .fileio import new_dir, read_js, read_json, write_js, write_json
from .questions import tracker_map

WEB = Path(__file__).resolve().parent / "web"
IMPORTANT = ("no_model", "unclear", "low", "tracker", "food", "verify_wrong", "verify_unclear", "no_verify", "still_unsure")


def add_model(data: dict, key: dict, model: dict | None) -> None:
    """Pre-fill from the first pass and the model / tracker flags (in place)."""
    tracks = {q["id"]: q for q in key["questions"]}
    for question in data["questions"]:
        qid = question["id"]
        flags = []
        answers = None if model is None else model["answers"].get(qid)
        if answers is None:
            flags.append("no_model")
        else:
            detail = model["details"][qid]
            question["model"] = {"map": answers, "note": detail["note"]}
            if "unclear" in answers.values():
                flags.append("unclear")
            flags.append(detail["confidence"])
            tracker = tracker_map(tracks[qid])
            if any(value != "unclear" and value != tracker[letter] for letter, value in answers.items()):
                flags.append("tracker")
        question["flags"] = flags


def add_boxes(data: dict, boxes: dict) -> None:
    for question in data["questions"]:
        question["boxes"] = boxes[question["id"]]


def add_scenes(data: dict, scenes: dict) -> None:
    for question in data["questions"]:
        if scenes[question["id"]]["scene"] == "food":
            question["flags"].append("food")


def add_legacy_review(data: dict, verified: dict, still_unsure: bool = True) -> list[dict]:
    for question in data["questions"]:
        legacy.add_review(question, verified)
    rows = []
    if still_unsure:
        for question in data["questions"]:
            letters = legacy.unsure_letters(question)
            if letters:
                question["flags"].append("still_unsure")
                rows.append({"id": question["id"], "letters": letters})
    return rows


def build_data(clips_data: dict, key: dict, model: dict | None = None, boxes: dict | None = None, scenes: dict | None = None, verified: dict | None = None, still_unsure: bool = True) -> dict:
    """Page data in the order the earlier builders applied their steps (so archived pages compare equal)."""
    data = copy.deepcopy(clips_data)
    add_model(data, key, model)
    if boxes is not None:
        add_boxes(data, boxes)
    if scenes is not None:
        add_scenes(data, scenes)
    if verified is not None:
        add_legacy_review(data, verified, still_unsure)
    return data


def link_or_copy(source: Path, target: Path, copy_files: bool) -> None:
    if copy_files:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copyfile(source, target)
    else:
        os.symlink(os.path.relpath(source.resolve(), target.parent.resolve()), target)


def run(args: argparse.Namespace) -> int:
    render_dir = Path(args.render)
    clips_data = read_js(render_dir / "data.js")
    key = read_json(Path(args.questions) / "questions_key.json")
    model = read_json(args.model) if args.model else None
    boxes = read_json(Path(args.frames) / "boxes.json")
    scenes = read_json(Path(args.scenes) / "scenes.json") if args.scenes else None
    verified = read_json(args.legacy_review) if args.legacy_review else None
    data = build_data(clips_data, key, model, boxes, scenes, verified)
    out = new_dir(Path(args.out))
    write_js(out / "data.js", "GOLD", data)
    shutil.copyfile(WEB / "index.html", out / "index.html")
    link_or_copy(Path(args.frames) / "frames.js", out / "frames.js", True)
    link_or_copy(render_dir / "clips", out / "clips", args.copy_clips)
    counts = Counter(f for q in data["questions"] for f in q["flags"])
    summary = {
        "questions": len(data["questions"]),
        "with_model": sum("model" in q for q in data["questions"]),
        "flags": dict(counts),
        "important": sum(any(f in IMPORTANT for f in q["flags"]) for q in data["questions"]),
        "meta": data["meta"],
    }
    write_json(out / "summary.json", summary, indent=1)
    print(summary, flush=True)
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("page", help="build the check page", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", type=Path, required=True, help="output directory of `idgold render` (data.js, clips/)")
    p.add_argument("--questions", type=Path, required=True, help="output directory of `idgold questions`")
    p.add_argument("--frames", type=Path, required=True, help="output directory of `idgold frames`")
    p.add_argument("--scenes", type=Path, help="output directory of `idgold scenes` (adds the feeding-area flag)")
    p.add_argument("--model", type=Path, help="model_answers.json of the first pass (pre-fill); omit for no pre-fill")
    p.add_argument("--legacy-review", type=Path, help="results of the retired model-review round (read only; reproduces older pages)")
    p.add_argument("--copy-clips", action="store_true", help="copy the clips instead of linking them")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run)
