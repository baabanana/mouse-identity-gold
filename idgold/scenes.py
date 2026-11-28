"""Scene label for each question: where the mice are (region group, feeding area), how many, gap distance.

`scene` is "food" when at least half of the group's box centres are within 40 px of a water / food region's
bounding box, otherwise the most common region group of those centres (see idgold.regions).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .fileio import new_dir, read_json, write_json
from .regions import classify, group_of, load_group_table, load_regions, outline, raw_regions

FOOD_MARGIN_PX = 40.0
FPS = 30


def food_boxes(record_dir: Path, table=None) -> list[tuple[float, float, float, float]]:
    boxes = []
    for region in raw_regions(record_dir):
        if group_of(region.get("name", ""), table) == "water_food":
            points = outline(region)
            boxes.append((points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()))
    return boxes


def food_distance(x: np.ndarray, y: np.ndarray, boxes) -> np.ndarray:
    best = np.full(len(x), np.inf)
    for x0, y0, x1, y1 in boxes:
        dx = np.maximum(np.maximum(x0 - x, x - x1), 0)
        dy = np.maximum(np.maximum(y0 - y, y - y1), 0)
        best = np.minimum(best, np.hypot(dx, dy))
    return best


def label_questions(questions: list[dict], tracks: pd.DataFrame, polygons, boxes) -> dict:
    by_track = {int(t): g.sort_values("frame_id") for t, g in tracks.groupby("track_id")}
    result = {}
    for question in questions:
        low, high = question["lo"], question["hi"]
        wanted = set(question["group"]) | {i["track"] for i in question["in"] + question["out"]}
        rows = pd.concat([by_track[t][(by_track[t]["frame_id"] >= low) & (by_track[t]["frame_id"] <= high)] for t in wanted if t in by_track])
        x, y = rows["cx"].to_numpy(dtype=float), rows["cy"].to_numpy(dtype=float)
        near_food = float((food_distance(x, y, boxes) <= FOOD_MARGIN_PX).mean())
        major = Counter(classify(x, y, polygons)).most_common(1)[0][0]
        scene = "food" if near_food >= 0.5 else major
        entry = {"kind": question["kind"], "scene": scene, "region": major, "near_food": round(near_food, 2), "n_in": len(question["in"]), "n_out": len(question["out"]), "group": len(question["group"]), "seconds": round((high - low) / FPS, 2)}
        if question["kind"] == "gap" and len(question["in"]) == 1 and len(question["out"]) == 1:
            before, after = by_track[question["in"][0]["track"]], by_track[question["out"][0]["track"]]
            end, start = before[before["frame_id"] <= high].iloc[-1], after[after["frame_id"] >= low].iloc[0]
            entry["gap_px"] = round(float(np.hypot(end["cx"] - start["cx"], end["cy"] - start["cy"])), 1)
            entry["gap_frames"] = int(start["frame_id"] - end["frame_id"])
        result[question["id"]] = entry
    return result


def run(args: argparse.Namespace) -> int:
    key = read_json(Path(args.questions) / "questions_key.json")
    tracks = pd.read_csv(Path(args.segments) / "tracks_window.csv")
    table = load_group_table(args.region_groups)
    result = label_questions(key["questions"], tracks, load_regions(args.record, table), food_boxes(args.record, table))
    out = new_dir(Path(args.out))
    write_json(out / "scenes.json", result)
    summary = {"questions": len(result), "scenes": dict(Counter(e["scene"] for e in result.values()))}
    write_json(out / "summary.json", summary, indent=1)
    print(summary, flush=True)
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("scenes", help="label each question with its region / scene", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", type=Path, required=True, help="record directory (arena/regions.json)")
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--region-groups", type=Path, help="JSON list of [keyword, group] pairs replacing the default table")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run)
