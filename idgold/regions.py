"""Arena regions: polygon outlines from `arena/regions.json` and the region group of a point.

Region names are free text; a keyword table maps them to groups. The default table has the Chinese names
used by the recording software and English equivalents; pass your own with `--region-groups file.json`
(a list of [keyword, group] pairs, first match wins).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PRIORITY = ("hide", "nest", "maze", "ramp", "water_food", "toy", "other_region")
DEFAULT_GROUPS: list[tuple[str, str]] = [
    ("躲避盒", "hide"),
    ("巢穴", "nest"),
    ("迷宫", "maze"),
    ("坡道", "ramp"),
    ("平台", "ramp"),
    ("摄水", "water_food"),
    ("摄食", "water_food"),
    ("玩具", "toy"),
    ("shelter", "hide"),
    ("hide", "hide"),
    ("nest", "nest"),
    ("maze", "maze"),
    ("ramp", "ramp"),
    ("platform", "ramp"),
    ("water", "water_food"),
    ("food", "water_food"),
    ("toy", "toy"),
]


def group_of(name: str, table: list[tuple[str, str]] | None = None) -> str:
    lowered = name.lower()
    for key, group in table or DEFAULT_GROUPS:
        if key.lower() in lowered:
            return group
    return "other_region"


def load_group_table(path: Path | None) -> list[tuple[str, str]] | None:
    if path is None:
        return None
    return [(str(k), str(g)) for k, g in json.loads(Path(path).read_text(encoding="utf-8"))]


def outline(region: dict) -> np.ndarray:
    shape = region.get("shape")
    if shape == "rect":
        r = region["rect"]
        return np.array([(r["x"], r["y"]), (r["x"] + r["w"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (r["x"], r["y"] + r["h"])], dtype=float)
    if shape == "circle":
        c = region["circle"]
        centre_x = c["cx"] if "cx" in c else c["x"]
        centre_y = c["cy"] if "cy" in c else c["y"]
        radius = c["r"] if "r" in c else c["radius"]
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        return np.column_stack([centre_x + radius * np.cos(angles), centre_y + radius * np.sin(angles)])
    if region.get("points"):
        return np.asarray(region["points"], dtype=float)
    raise ValueError(f"unsupported region {region.get('name')!r}: shape={shape}, keys={sorted(region)}")


def raw_regions(record_dir: Path) -> list[dict]:
    return json.loads((Path(record_dir) / "arena" / "regions.json").read_text(encoding="utf-8"))["content"]["regions"]


def load_regions(record_dir: Path, table: list[tuple[str, str]] | None = None) -> list[tuple[str, np.ndarray]]:
    return [(group_of(region.get("name", ""), table), outline(region)) for region in raw_regions(record_dir)]


def contains(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Even-odd ray casting; points exactly on an edge may fall either way (as with any point-in-polygon test)."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    xs, ys = polygon[:, 0], polygon[:, 1]
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < x_cross)
        j = i
    return inside


def classify(x: np.ndarray, y: np.ndarray, polygons: list[tuple[str, np.ndarray]]) -> np.ndarray:
    labels = np.full(len(x), "open", dtype=object)
    finite = np.isfinite(x) & np.isfinite(y)
    labels[~finite] = "none"
    points = np.column_stack([x[finite], y[finite]])
    indices = np.flatnonzero(finite)
    for group in reversed(PRIORITY):  # highest priority written last
        for name, polygon in polygons:
            if name == group and len(points):
                labels[indices[contains(polygon, points)]] = group
    return labels
