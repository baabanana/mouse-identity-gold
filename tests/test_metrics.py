"""Metrics on a small synthetic set of questions, answers and identity rows."""
import csv
import json

import pandas as pd
import pytest

from idgold import metrics, stats


def item(label, track, first, last):
    return {"label": label, "track": track, "from": first, "to": last, "colour": [0, 0, 0]}


def question(qid, kind, ins, outs):
    return {"id": qid, "event": "E" + qid[1:], "kind": kind, "slice": 0, "slices": 1, "lo": 0, "hi": 69, "group": sorted({t for _, t in ins + outs}),
            "in": [item(label, track, 0, 19) for label, track in ins], "out": [item(label, track, 50, 69) for label, track in outs]}


QUESTIONS = [
    # Q0001: tracker says A->2, B->3, C->1.  gold A->2 (correct), B->1 (swap), C->gone (false_continue)
    question("Q0001", "contact", [("A", 1), ("B", 2), ("C", 3)], [("1", 3), ("2", 1), ("3", 2)]),
    # Q0002: tracker says A->1, B->gone.  gold A->1 (correct), B->unclear
    question("Q0002", "contact", [("A", 4), ("B", 5)], [("1", 4)]),
    # Q0003: tracker says A->gone, B->1.  gold A->2 (broken), B->1 (correct)
    question("Q0003", "contact", [("A", 6), ("B", 7)], [("1", 7), ("2", 8)]),
    # Q0004: gap, the in and out items are different tracks
    question("Q0004", "gap", [("A", 9)], [("1", 10)]),
    # Q0005: tracker says A->gone, B->1.  gold A->gone (correct), B->1 (correct); identity: label of A does not reappear
    question("Q0005", "contact", [("A", 11), ("B", 12)], [("1", 12), ("2", 13)]),
    # Q0006: only a model answer
    question("Q0006", "contact", [("A", 14), ("B", 15)], [("1", 14), ("2", 15)]),
    # Q0007: no answer at all
    question("Q0007", "contact", [("A", 16)], [("1", 16)]),
]

ANSWERS = {
    "Q0001": {"map": {"A": "2", "B": "1", "C": "gone"}, "source": "human"},
    "Q0002": {"map": {"A": "1", "B": "unclear"}, "source": "human"},
    "Q0003": {"map": {"A": "2", "B": "1"}, "source": "human"},
    "Q0004": {"map": {"A": "1"}, "source": "human"},
    "Q0005": {"map": {"A": "gone", "B": "1"}, "source": "human"},
    "Q0006": {"map": {"A": "2", "B": "1"}, "source": "model_first_pass"},
}

SCENES = {
    "Q0001": {"kind": "contact", "scene": "food"},
    "Q0002": {"kind": "contact", "scene": "food"},
    "Q0003": {"kind": "contact", "scene": "maze"},
    "Q0004": {"kind": "gap", "scene": "maze"},
    "Q0005": {"kind": "contact", "scene": "open"},
    "Q0006": {"kind": "contact", "scene": "open"},
}


def identity_frame():
    rows = []

    def put(track, ranges):
        for first, last, tag in ranges:
            rows.extend({"frame_id": f, "track_id": track, "mouse_id": tag} for f in range(first, last + 1))

    put(1, [(0, 19, "T01"), (50, 69, "T01")])            # A of Q0001 and its out item "2": same tag
    put(2, [(0, 19, "T02"), (50, 69, "T02")])
    put(3, [(0, 19, "T03"), (50, 69, "T03")])            # out "1" is track 3: gold B->1 is a wrong tag; C(gone) jumped to out "1"
    put(4, [(0, 19, "unknown"), (50, 69, "T04")])         # Q0002 A: start unknown -> unresolved
    put(5, [(0, 19, "T05")])
    put(6, [(0, 19, "T06")])                              # Q0003 A -> out "2" = track 8 which is unknown -> unresolved
    put(7, [(0, 19, "T07"), (50, 69, "T07")])
    put(8, [(50, 69, "unknown")])
    put(9, [(0, 19, "T09")])                              # gap: in T09, out T09 -> correct
    put(10, [(50, 69, "T09")])
    put(11, [(0, 19, "T11")])                             # Q0005 A gone, T11 not among the out tags -> correct
    put(12, [(0, 19, "T12"), (50, 69, "T12")])
    put(13, [(50, 69, "T13")])
    return pd.DataFrame(rows)


@pytest.fixture
def index():
    return metrics.IdentityIndex(identity_frame())


def by_key(letters):
    return {(r["qid"], r["letter"]): r for r in letters}


def test_tracker_map_and_outcomes():
    q = QUESTIONS[0]
    assert metrics.tracker_map(q) == {"A": "2", "B": "3", "C": "1"}
    assert metrics.tracker_map(QUESTIONS[1]) == {"A": "1", "B": "gone"}
    assert metrics.tracker_outcome("2", "2") == "correct"
    assert metrics.tracker_outcome("1", "3") == "swap"
    assert metrics.tracker_outcome("2", "gone") == "broken"
    assert metrics.tracker_outcome("gone", "1") == "false_continue"
    assert metrics.tracker_outcome("gone", "gone") == "correct"
    assert metrics.tracker_outcome("unclear", "1") == "unclear"
    assert metrics.tracker_outcome("unclear", "gone") == "unclear"


def test_letters_tracker_outcomes_and_sources(index):
    result, letters = metrics.compute(QUESTIONS, ANSWERS, ["human"], SCENES, index)
    rows = by_key(letters)
    assert {k: r["tracker_outcome"] for k, r in rows.items()} == {
        ("Q0001", "A"): "correct", ("Q0001", "B"): "swap", ("Q0001", "C"): "false_continue",
        ("Q0002", "A"): "correct", ("Q0002", "B"): "unclear",
        ("Q0003", "A"): "broken", ("Q0003", "B"): "correct",
        ("Q0004", "A"): "n/a_gap",
        ("Q0005", "A"): "correct", ("Q0005", "B"): "correct",
    }
    assert result["inputs"]["excluded_by_source"] == {"model_first_pass": 1}
    assert result["inputs"]["no_gold"] == 1
    assert result["meta"]["provisional"] is False
    assert all(r["provisional"] == "" for r in letters)

    overall = result["tracker"]["overall"]
    assert overall["counts"] == {"correct": 5, "swap": 1, "broken": 1, "false_continue": 1, "unclear": 1}
    assert overall["n_letters"] == 8                       # unclear is not in the denominator
    assert overall["letter_accuracy"]["x"] == 5 and overall["letter_accuracy"]["n"] == 8
    assert overall["letter_accuracy"]["rate"] == pytest.approx(5 / 8)
    low, high = stats.clopper_pearson(5, 8)
    assert overall["letter_accuracy"]["lo"] == pytest.approx(low) and overall["letter_accuracy"]["hi"] == pytest.approx(high)
    # questions with a non-unclear letter: Q1 (wrong), Q2 (A correct, B unclear -> correct), Q3 (wrong), Q5 (correct)
    assert (overall["question_accuracy"]["x"], overall["question_accuracy"]["n"]) == (2, 4)

    # gap is not scored for the tracker
    assert result["tracker"]["by_kind"]["gap"]["not_applicable"] is True
    assert result["tracker"]["by_kind"]["gap"]["n_letters"] == 1
    assert result["tracker"]["by_kind"]["contact"]["n_letters"] == 8


def test_identity_outcomes(index):
    result, letters = metrics.compute(QUESTIONS, ANSWERS, ["human"], SCENES, index)
    rows = by_key(letters)
    expect = {
        ("Q0001", "A"): ("T01", "T01", "correct"),
        ("Q0001", "B"): ("T02", "T03", "wrong"),
        ("Q0001", "C"): ("T03", "", "wrong"),              # gold gone but T03 is the tag of out item "1"
        ("Q0002", "A"): ("unknown", "", "unresolved"),
        ("Q0002", "B"): ("T05", "", "unclear"),
        ("Q0003", "A"): ("T06", "unknown", "unresolved"),
        ("Q0003", "B"): ("T07", "T07", "correct"),
        ("Q0004", "A"): ("T09", "T09", "correct"),
        ("Q0005", "A"): ("T11", "", "correct"),
        ("Q0005", "B"): ("T12", "T12", "correct"),
    }
    # the unclear letter keeps the s of its box but gets no outcome that counts
    for key, (s, e, outcome) in expect.items():
        assert (rows[key]["s"], rows[key]["e"], rows[key]["identity_outcome"]) == (s, e, outcome), key
    assert rows[("Q0001", "C")]["identity_note"] == "label_jumped_to_out=1"
    assert rows[("Q0002", "A")]["identity_note"] == "s_unknown"
    assert rows[("Q0003", "A")]["identity_note"] == "e_unknown"

    overall = result["identity"]["overall"]
    assert overall["counts"] == {"correct": 5, "wrong": 2, "unresolved": 2, "unclear": 1}
    assert (overall["lenient"]["x"], overall["lenient"]["n"]) == (5, 7)
    assert (overall["strict"]["x"], overall["strict"]["n"]) == (5, 9)
    assert (overall["coverage"]["x"], overall["coverage"]["n"]) == (7, 9)
    assert overall["unresolved_reasons"] == {"s_unknown": 1, "e_unknown": 1}
    # strict question level: Q0004, Q0005 only (Q1 wrong, Q2/Q3 unresolved)
    assert (overall["question_strict"]["x"], overall["question_strict"]["n"]) == (2, 5)
    # lenient question level: questions with >=1 resolved letter: Q1(wrong) Q3(B ok) Q4 Q5 -> 3 of 4 ok
    assert (overall["question_lenient"]["x"], overall["question_lenient"]["n"]) == (3, 4)
    # gap is reported for the identity layer
    assert result["identity"]["by_kind"]["gap"]["counts"]["correct"] == 1


def test_breakdowns(index):
    result, _ = metrics.compute(QUESTIONS, ANSWERS, ["human"], SCENES, index)
    tracker, ident = result["tracker"], result["identity"]
    assert set(tracker["by_scene"]) == {"food", "maze", "open"}          # gap-only keys do not appear in the tracker tables
    assert tracker["by_scene"]["food"]["counts"]["swap"] == 1
    assert tracker["by_scene"]["maze"]["n_letters"] == 2                 # Q0003 only; the gap letter is not counted
    assert ident["by_scene"]["maze"]["n_letters"] == 3                   # Q0003 + gap Q0004
    assert tracker["by_group_size"]["3"]["n_letters"] == 3
    assert tracker["by_group_size"]["2"]["n_letters"] == 5               # Q2, Q3, Q5 minus the unclear
    assert list(ident["by_group_size"]) == ["1", "2", "3"]
    assert "by_source" not in tracker                                    # a single source


def test_provisional_sources_are_labelled(index):
    result, letters = metrics.compute(QUESTIONS, ANSWERS, ["human", "model_first_pass"], SCENES, index)
    assert result["meta"]["provisional"] is True
    assert result["meta"]["provisional_sources"] == ["model_first_pass"]
    assert set(result["tracker"]["by_source"]) == {"human", "model_first_pass"}
    assert result["tracker"]["by_source"]["model_first_pass"]["provisional"] is True
    assert result["tracker"]["by_source"]["human"]["provisional"] is False
    assert result["identity"]["by_source"]["model_first_pass"]["provisional"] is True
    flagged = {r["source"]: r["provisional"] for r in letters}
    assert flagged == {"human": "", "model_first_pass": "yes"}
    md = metrics.render_md(result)
    assert "暂定" in md and "model_first_pass" in md


def test_bad_gold_is_reported_not_scored(index):
    answers = {"Q0003": {"map": {"A": "7", "B": "1"}, "source": "human"},      # number 7 does not exist
               "Q0002": {"map": {"A": "1"}, "source": "human"},                 # letter B missing
               "Q9999": {"map": {"A": "1"}, "source": "human"}}                 # not in the question key
    result, letters = metrics.compute(QUESTIONS, answers, ["human"], SCENES, index)
    assert result["inputs"]["invalid_gold"] == ["Q0003:A=7"]
    assert result["inputs"]["missing_letters"] == 1
    assert result["inputs"]["gold_not_in_key"] == 1
    assert {(r["qid"], r["letter"]) for r in letters} == {("Q0003", "B"), ("Q0002", "A")}


def test_without_scenes_and_identity():
    result, letters = metrics.compute(QUESTIONS, ANSWERS, ["human"])
    assert "by_scene" not in result["tracker"]
    assert result["identity"] == {"available": False}
    assert all(r["s"] == "" and r["identity_outcome"] == "" and r["scene"] == "" for r in letters)
    assert "没有提供 identity_window.csv" in metrics.render_md(result)


def make_rows(first, last, tags):
    return [{"frame_id": f, "track_id": 1, "mouse_id": tag} for f, tag in zip(range(first, last + 1), tags)]


def test_item_identity_majority_rule():
    def one(tags, first=0, last=None):
        frame = pd.DataFrame(make_rows(0, len(tags) - 1, tags))
        return metrics.IdentityIndex(frame).item(1, first, len(tags) - 1 if last is None else last)

    assert one(["T05"] * 8 + ["unknown"] * 2)["id"] == "T05"
    assert one(["T05"] * 4 + ["unknown"] * 6)["id"] == "unknown"      # known tags are not the majority
    assert one(["T05"] * 5 + ["unknown"] * 5)["id"] == "unknown"      # exactly half is not a majority
    # unknown is the single most common value, but known tags together are the majority -> the known plurality wins
    assert one(["T05"] * 4 + ["T06"] * 3 + ["unknown"] * 5 + ["T05"] * 1)["id"] == "T05"
    tie = one(["T05"] * 5 + ["T06"] * 5)
    assert tie["id"] == "unknown" and tie["tie"] is True
    assert one(["T05"] * 3 + ["T06"] * 2)["id"] == "T05"
    index = metrics.IdentityIndex(pd.DataFrame(make_rows(10, 14, ["T05"] * 5)))
    assert index.item(1, 0, 9)["id"] == "missing"                     # no rows in range
    assert index.item(2, 10, 14)["id"] == "missing"                   # unknown track
    assert index.item(1, 12, 100)["rows"] == 3                        # missing frames are ignored, range is inclusive
    assert index.item(1, 10, 10)["id"] == "T05"


def test_read_identity_keeps_tags_as_strings(tmp_path):
    path = tmp_path / "identity_window.csv"
    path.write_text("frame_id,track_id,mouse_id\n1,7,0815\n2,7,1E5\n3,7,unknown\n4,7,\n", encoding="utf-8")
    frame = metrics.read_identity(path)
    assert list(frame["mouse_id"]) == ["0815", "1E5", "unknown", ""]
    index = metrics.IdentityIndex(frame)
    tie = index.item(7, 1, 2)                                                    # 0815 vs 1E5: one row each
    assert tie["id"] == "unknown" and tie["tie"] is True
    assert index.item(7, 2, 2)["id"] == "1E5"
    assert not metrics.is_known("") and not metrics.is_known("unknown") and not metrics.is_known(float("nan"))
    assert metrics.is_known("0815")


def test_cli_writes_outputs(tmp_path, index):
    qpath, gpath, spath, ipath = (tmp_path / n for n in ("questions_key.json", "gold.json", "scenes.json", "identity_window.csv"))
    qpath.write_text(json.dumps({"meta": {"seed": 1}, "questions": QUESTIONS}), encoding="utf-8")
    gpath.write_text(json.dumps({"meta": {}, "answers": ANSWERS}), encoding="utf-8")
    spath.write_text(json.dumps(SCENES), encoding="utf-8")
    identity_frame().to_csv(ipath, index=False)
    out = tmp_path / "out"
    argv = ["--questions", str(qpath), "--gold", str(gpath), "--scenes", str(spath), "--identity", str(ipath), "--out", str(out)]
    assert metrics.main(argv) == 0
    data = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert data["tracker"]["overall"]["letter_accuracy"]["x"] == 5
    assert data["identity"]["overall"]["strict"]["n"] == 9
    assert data["meta"]["questions_meta"] == {"seed": 1}
    assert "## 一、跟踪器" in (out / "metrics.md").read_text(encoding="utf-8")
    with open(out / "letters.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10
    assert list(rows[0])[:11] == ["qid", "kind", "scene", "letter", "gold", "tracker", "tracker_outcome", "s", "e", "identity_outcome", "source"]
    with pytest.raises(FileExistsError):
        metrics.main(argv)                                              # results are never overwritten
    out2 = tmp_path / "out_prov"
    assert metrics.main(["--questions", str(qpath), "--gold", str(gpath), "--sources", "human,model_first_pass", "--out", str(out2)]) == 0
    assert json.loads((out2 / "metrics.json").read_text(encoding="utf-8"))["meta"]["provisional"] is True


def test_registers_in_cli_parser():
    import argparse

    parser = argparse.ArgumentParser()
    metrics.add_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["metrics", "--questions", "q.json", "--gold", "g.json", "--out", "o"])
    assert args.func is metrics.run and args.sources == "human" and args.scenes is None and args.identity is None


def test_an_item_without_identity_rows_is_not_a_tag():
    """"missing" (no identity row for the item) is unresolved like "unknown" (docs/metrics.md 3.1, 3.2): before
    2026-11-27 it counted as a tag, so a letter answered gone with both sides missing was "wrong" (label jumped) and a
    number with both sides missing was "correct"."""
    missing = {"id": "missing", "rows": 0, "known": 0, "share": None, "tie": False}
    assert not metrics.is_known("missing") and not metrics.is_known("MISSING")
    assert metrics.identity_outcome("gone", missing, {"1": missing})[0] == "unresolved"
    assert metrics.identity_outcome("1", missing, {"1": missing})[0] == "unresolved"
    known = {"id": "T05", "rows": 3, "known": 3, "share": 1.0, "tie": False}
    assert metrics.identity_outcome("gone", known, {"1": missing}) == ("correct", "", "")     # an end without rows cannot be T05
    assert metrics.identity_outcome("1", known, {"1": missing})[:2] == ("unresolved", "missing")
