from collections import Counter

import numpy as np
import pandas as pd

from idgold import questions
from idgold.fileio import read_json


def test_synthetic_questions(work):
    key = read_json(work / "questions" / "questions_key.json")
    qs = key["questions"]
    kinds = Counter(q["kind"] for q in qs)
    assert kinds == {"contact": 1, "gap": 1}
    assert key["skipped"] == {"appear": 1, "disappear": 1}
    contact = next(q for q in qs if q["kind"] == "contact")
    assert sorted(i["track"] for i in contact["in"]) == [1, 2]
    assert sorted(i["label"] for i in contact["in"]) == ["A", "B"] and sorted(i["label"] for i in contact["out"]) == ["1", "2"]
    assert contact["lo"] == 1076 - 30 and contact["hi"] == 1143 + 30  # edges within 8 px from 1076 to 1143
    gap = next(q for q in qs if q["kind"] == "gap")
    assert [i["track"] for i in gap["in"]] == [3] and [i["track"] for i in gap["out"]] == [4]
    assert [q["id"] for q in qs] == ["Q0001", "Q0002"]
    assert key["meta"]["seed"] == 3


def _payload_one_long_contact(length: int):
    rows = []
    for f in range(length):
        rows += [{"frame_id": f, "track_id": 1, "cx": 0, "cy": 0, "w": 10, "h": 10}, {"frame_id": f, "track_id": 2, "cx": 5, "cy": 0, "w": 10, "h": 10}]
    tracks = pd.DataFrame(rows)
    episodes = [{"a": 1, "b": 2, "first": 0, "last": length - 1}]
    payload = {"f0": 0, "f1": length - 1, "segments": [], "events": [{"id": "E0000", "kind": "contact", "first": 0, "last": length - 1, "members": {"1": [[0, length - 1]], "2": [[0, length - 1]]}}]}
    return payload, episodes, tracks


def test_long_event_is_sliced_and_slices_share_boundaries():
    payload, episodes, tracks = _payload_one_long_contact(600)
    qs, skipped = questions.build_questions(payload, episodes, tracks, questions.DEFAULTS, np.random.default_rng(0))
    assert len(qs) == 4 and not skipped  # 599 frames / 150 -> 4 slices
    for a, b in zip(qs, qs[1:]):
        assert a["hi"] == b["lo"]
    assert all(q["slices"] == 4 for q in qs)


def test_same_seed_same_questions_and_labels_are_random():
    payload, episodes, tracks = _payload_one_long_contact(600)
    a, _ = questions.build_questions(payload, episodes, tracks, questions.DEFAULTS, np.random.default_rng(5))
    b, _ = questions.build_questions(payload, episodes, tracks, questions.DEFAULTS, np.random.default_rng(5))
    c, _ = questions.build_questions(payload, episodes, tracks, questions.DEFAULTS, np.random.default_rng(6))
    assert a == b
    assert a != c


def test_tracker_map():
    q = {"in": [{"label": "A", "track": 1}, {"label": "B", "track": 2}], "out": [{"label": "1", "track": 2}, {"label": "2", "track": 9}]}
    assert questions.tracker_map(q) == {"A": "gone", "B": "1"}


def test_bgr_to_hex():
    assert questions.bgr_to_hex([0, 150, 255]) == "#ff9600"
