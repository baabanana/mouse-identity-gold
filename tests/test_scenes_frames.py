import numpy as np

from idgold import regions
from idgold.fileio import read_js, read_json


def test_point_in_polygon_shapes():
    rect = regions.outline({"shape": "rect", "rect": {"x": 0, "y": 0, "w": 10, "h": 10}})
    circle = regions.outline({"shape": "circle", "circle": {"x": 50, "y": 50, "radius": 5}})
    tri = regions.outline({"points": [[0, 20], [20, 20], [0, 40]]})
    pts = np.array([[5, 5], [15, 5], [50, 53], [50, 58], [2, 22], [18, 38]], dtype=float)
    assert regions.contains(rect, pts).tolist() == [True, False, False, False, False, False]
    assert regions.contains(circle, pts).tolist() == [False, False, True, False, False, False]
    assert regions.contains(tri, pts).tolist() == [False, False, False, False, True, False]


def test_group_table_and_priority():
    assert regions.group_of("摄食区 2") == "water_food"
    assert regions.group_of("Maze A") == "maze"
    assert regions.group_of("whatever") == "other_region"
    assert regions.group_of("x", [("x", "toy")]) == "toy"
    polys = [("maze", regions.outline({"shape": "rect", "rect": {"x": 0, "y": 0, "w": 10, "h": 10}})), ("hide", regions.outline({"shape": "rect", "rect": {"x": 0, "y": 0, "w": 5, "h": 5}}))]
    labels = regions.classify(np.array([2.0, 8.0, 50.0, np.nan]), np.array([2.0, 8.0, 50.0, 1.0]), polys)
    assert labels.tolist() == ["hide", "maze", "open", "none"]


def test_scenes_on_synthetic(work):
    scenes = read_json(work / "scenes" / "scenes.json")
    assert scenes["Q0001"]["scene"] == "maze"  # tracks 1 and 2 meet inside the maze polygon
    gap = scenes["Q0002"]
    assert gap["kind"] == "gap" and gap["gap_frames"] == 20 and gap["gap_px"] > 0


def test_frames_overlay(work):
    overlay = read_js(work / "frames" / "frames.js")
    key = read_json(work / "questions" / "questions_key.json")
    q = key["questions"][0]
    entry = overlay[q["id"]]
    assert len(entry["f"]) == q["hi"] - q["lo"] + 1  # one list per real frame
    assert all(len(flat) % 5 == 0 for flat in entry["f"])
    assert [i["to"] for i in entry["in"]] == [19, 19]
    assert all(o["from"] == len(entry["f"]) - 20 for o in entry["out"])
    boxes = read_json(work / "frames" / "boxes.json")
    assert all(item["box"] is not None for side in boxes[q["id"]].values() for item in side)
