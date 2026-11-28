"""Merge the human check with the pre-answers into the gold answers, recording each question's source.

Order of precedence per question: confirmed by a person (`human`); marked wrong but not yet corrected
(`human_marked_wrong_not_fixed`, keeps the person's current map); answered from RFID because a person could not judge it
(`rfid`, the map stored with the answer, docs/0003; not gold, metrics leave it out unless asked); the pre-answer (`model_verified` when an
old review result was merged into the page, else `model_first_pass`); otherwise `none`.
Only `human` answers are gold; the other sources are listed so that nothing is silently promoted.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .fileio import read_js, read_json, write_atomic


def progress_answers(progress: dict) -> dict:
    """Answers from a progress snapshot ({key, savedAt, state}) or an exported result ({meta, answers})."""
    if "state" in progress:
        return progress["state"]["answers"]
    answers = {}
    for qid, record in progress["answers"].items():
        verdict = record.get("verdict")
        answers[qid] = {"map": record["map"], "confirmed": verdict == "right", "verdict": verdict, "changed": record.get("changed"), "ms": record.get("ms", 0)}
    return answers


def page_key(meta: dict) -> str:
    return f"gold_check_{meta['session']}_{meta['hour']}_seed{meta['seed']}"


def check_meta(progress: dict, meta: dict) -> None:
    if "key" in progress and progress["key"] not in (page_key(meta), page_key(meta) + "_blind"):
        raise ValueError(f"progress is for {progress['key']!r}, the page is {page_key(meta)!r}")
    other = progress.get("meta")
    if other and any(other.get(k) != meta.get(k) for k in ("session", "hour", "seed")):
        raise ValueError(f"progress meta {other} does not match the page meta {meta}")


def merge(data: dict, answers: dict) -> dict:
    merged = {}
    for question in data["questions"]:
        record = answers.get(question["id"], {})
        if record.get("confirmed"):
            mapping, source = record["map"], "human"
        elif record.get("verdict") == "wrong":
            mapping, source = record["map"], "human_marked_wrong_not_fixed"
        elif record.get("verdict") == "rfid":                 # a person could not judge it: the map stored from RFID (docs/0003)
            mapping, source = record["map"], "rfid"
        elif "proposal" in question:
            mapping, source = question["proposal"], "model_verified" if "verify" in question else "model_first_pass"
        elif "model" in question:
            mapping, source = question["model"]["map"], "model_first_pass"
        else:
            mapping, source = {}, "none"
        merged[question["id"]] = {"map": mapping, "source": source, "still_unsure": "still_unsure" in question["flags"]}
    return {"meta": data["meta"], "answers": merged}


def run(args: argparse.Namespace) -> int:
    data = read_js(Path(args.page) / "data.js")
    progress = read_json(args.state)
    check_meta(progress, data["meta"])
    result = merge(data, progress_answers(progress))
    write_atomic(Path(args.out), json.dumps(result, indent=0))
    sources = Counter(v["source"] for v in result["answers"].values())
    print(json.dumps({"questions": len(result["answers"]), "sources": dict(sources), "still_unsure": sum(v["still_unsure"] for v in result["answers"].values())}))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("merge", help="merge human checks and pre-answers into the gold answers", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--page", type=Path, required=True, help="check page directory (data.js)")
    p.add_argument("--state", type=Path, required=True, help="progress file (server state, old browser snapshot or exported result)")
    p.add_argument("--out", type=Path, required=True, help="gold answers JSON (must not exist)")
    p.set_defaults(func=run)
