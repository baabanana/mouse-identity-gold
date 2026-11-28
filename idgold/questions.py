"""Build the questions: one per (5-second slice of an event, local group of mice in contact).

Each question asks only: which end number is each start letter? Start boxes get letters A, B, ... and end
boxes numbers 1, 2, ... in random order with random colours, so labels carry no hint. Long contact events
are cut into slices of about `slice` frames (padded by `pad` frames before and after the event); within a
slice the tracks are grouped by the contacts that actually happen in it. Gap events (track breaks) are
one question each; appear / disappear events are not asked.

The random generator is called in a fixed order, so the same segments and seed give the same questions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .fileio import new_dir, read_json, write_json
from .segments import Union, contact_episodes

PALETTE = [(60, 220, 60), (0, 150, 255), (255, 120, 40), (40, 220, 240), (240, 80, 200), (120, 255, 200), (90, 90, 255), (255, 200, 120), (0, 255, 255), (200, 140, 255), (160, 255, 60), (255, 255, 90), (60, 160, 200), (180, 60, 255), (120, 200, 120), (220, 220, 60)]  # BGR
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PRESENCE_TOLERANCE = 5
DEFAULTS = {"slice": 150, "pad": 30, "label_frames": 20}


def bgr_to_hex(colour) -> str:
    return f"#{int(colour[2]):02x}{int(colour[1]):02x}{int(colour[0]):02x}"


def event_episodes(event: dict, episodes: list[dict]) -> list[dict]:
    members = event["members"]
    return [
        ep
        for ep in episodes
        if str(ep["a"]) in members and str(ep["b"]) in members and any(a <= ep["first"] <= b for a, b in members[str(ep["a"])])
    ]


def slice_groups(active: list[dict]) -> list[set[int]]:
    tracks = sorted({ep["a"] for ep in active} | {ep["b"] for ep in active})
    position = {t: i for i, t in enumerate(tracks)}
    union = Union(len(tracks))
    for ep in active:
        union.join(position[ep["a"]], position[ep["b"]])
    grouped: dict[int, set[int]] = defaultdict(set)
    for track in tracks:
        grouped[union.find(position[track])].add(track)
    return list(grouped.values())


def build_questions(payload: dict, episodes: list[dict], tracks: pd.DataFrame, config: dict, rng: np.random.Generator) -> tuple[list[dict], Counter]:
    f0, f1 = payload["f0"], payload["f1"]
    frames_of = tracks.groupby("track_id")["frame_id"].apply(lambda s: np.sort(s.to_numpy())).to_dict()
    if len(LETTERS) < 2:
        raise AssertionError

    def present(track: int, low: int, high: int) -> bool:
        frames = frames_of.get(track)
        return frames is not None and bool(((frames >= low) & (frames <= high)).any())

    def labelled(items_in: list[tuple], items_out: list[tuple]) -> tuple[list[dict], list[dict]]:
        if len(items_in) > len(LETTERS):
            raise ValueError(f"{len(items_in)} start mice in one question; at most {len(LETTERS)} letters")
        in_order, out_order = rng.permutation(len(items_in)), rng.permutation(len(items_out))
        in_colours, out_colours = rng.permutation(len(PALETTE)), rng.permutation(len(PALETTE))
        coded_in = [{"label": LETTERS[i], "track": items_in[k][0], "from": items_in[k][1], "to": items_in[k][2], "colour": [int(c) for c in PALETTE[int(in_colours[i % len(PALETTE)])]]} for i, k in enumerate(in_order)]
        coded_out = [{"label": str(i + 1), "track": items_out[k][0], "from": items_out[k][1], "to": items_out[k][2], "colour": [int(c) for c in PALETTE[int(out_colours[i % len(PALETTE)])]]} for i, k in enumerate(out_order)]
        return coded_in, coded_out

    questions, skipped = [], Counter()
    label_frames = config["label_frames"]
    segments = payload["segments"]
    for event in payload["events"]:
        if event["kind"] == "contact":
            own = event_episodes(event, episodes)
            low, high = max(f0, event["first"] - config["pad"]), min(f1, event["last"] + config["pad"])
            span = high - low
            count = max(1, int(round(span / config["slice"])))
            for index in range(count):
                start, end = low + round(span * index / count), low + round(span * (index + 1) / count)
                active = [ep for ep in own if ep["first"] <= end and ep["last"] >= start]
                for group in slice_groups(active):
                    in_items = [(t, start, start + label_frames - 1) for t in sorted(group) if present(t, start, start + PRESENCE_TOLERANCE)]
                    out_items = [(t, end - label_frames + 1, end) for t in sorted(group) if present(t, end - PRESENCE_TOLERANCE, end)]
                    if not in_items or not out_items:
                        skipped["contact_no_start" if not in_items else "contact_no_end"] += 1
                        continue
                    coded_in, coded_out = labelled(in_items, out_items)
                    questions.append({"event": event["id"], "kind": "contact", "slice": index, "slices": count, "lo": start, "hi": end, "group": sorted(group), "in": coded_in, "out": coded_out})
        elif event["kind"] == "gap":
            ins = [s for s in segments if s["to_event"] == event["id"]]
            outs = [s for s in segments if s["from_event"] == event["id"]]
            low, high = max(f0, event["first"] - config["pad"]), min(f1, event["last"] + config["pad"])
            in_items = [(s["track_id"], max(low, s["f_end"] - label_frames + 1), s["f_end"]) for s in ins]
            out_items = [(s["track_id"], s["f_start"], min(high, s["f_start"] + label_frames - 1)) for s in outs]
            coded_in, coded_out = labelled(in_items, out_items)
            questions.append({"event": event["id"], "kind": "gap", "slice": 0, "slices": 1, "lo": low, "hi": high, "group": sorted({s["track_id"] for s in ins + outs}), "in": coded_in, "out": coded_out})
        else:
            skipped[event["kind"]] += 1
    questions.sort(key=lambda q: (q["lo"], q["hi"], q["group"]))
    for number, question in enumerate(questions, start=1):
        question["id"] = f"Q{number:04d}"
    return questions, skipped


def load_segments(directory: Path) -> tuple[dict, pd.DataFrame]:
    payload = read_json(Path(directory) / "segments.json")
    tracks = pd.read_csv(Path(directory) / "tracks_window.csv")
    return payload, tracks


def tracker_map(question: dict) -> dict[str, str]:
    """The tracker's own answer: the end number on the same track, else "gone"."""
    ending = {item["track"]: item["label"] for item in question["out"]}
    return {item["label"]: ending.get(item["track"], "gone") for item in question["in"]}


def run(args: argparse.Namespace) -> int:
    payload, tracks = load_segments(args.segments)
    episodes = contact_episodes(tracks, payload["margin_px"], args.episode_gap)
    config = {"slice": args.slice, "pad": args.pad, "label_frames": args.label_frames}
    questions, skipped = build_questions(payload, episodes, tracks, config, np.random.default_rng(args.seed))
    meta = {"session": payload["session"], "hour": payload["hour"], "f0": payload["f0"], "f1": payload["f1"], "seed": args.seed}
    out = new_dir(Path(args.out))
    write_json(out / "questions_key.json", {"meta": meta, "questions": questions, "skipped": dict(skipped), "config": config})
    sizes = Counter((len(q["in"]), len(q["out"])) for q in questions)
    summary = {
        "questions": len(questions),
        "by_kind": dict(Counter(q["kind"] for q in questions)),
        "skipped": dict(skipped),
        "in_out_sizes": {f"{a}->{b}": n for (a, b), n in sizes.most_common(16)},
        "max_group": max((len(q["group"]) for q in questions), default=0),
    }
    write_json(out / "summary.json", summary, indent=1)
    print(summary, flush=True)
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("questions", help="build the start-to-end questions for every event", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segments", type=Path, required=True, help="output directory of `idgold segment`")
    p.add_argument("--seed", type=int, required=True, help="random seed for labels and colours (record it; it is part of the page's storage key)")
    p.add_argument("--slice", type=int, default=DEFAULTS["slice"], help="slice length in frames (default 150 = 5 s)")
    p.add_argument("--pad", type=int, default=DEFAULTS["pad"], help="frames shown before and after an event")
    p.add_argument("--label-frames", type=int, default=DEFAULTS["label_frames"], help="frames a start letter / end number stays on screen")
    p.add_argument("--episode-gap", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run)
