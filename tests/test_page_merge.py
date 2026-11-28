import json
from argparse import Namespace

import pytest

from idgold import cli, legacy, merge, page

META = {"session": "rec_synth", "hour": "2026-01-01_10h", "f0": 0, "f1": 99, "seed": 3}


def clips_data():
    return {"meta": dict(META), "questions": [
        {"id": "Q0001", "clip": "clips/Q0001.mp4", "seconds": 2.0, "in": [{"label": "A", "colour": "#000001"}, {"label": "B", "colour": "#000002"}], "out": [{"label": "1", "colour": "#000003"}, {"label": "2", "colour": "#000004"}]},
        {"id": "Q0002", "clip": "clips/Q0002.mp4", "seconds": 2.0, "in": [{"label": "A", "colour": "#000001"}], "out": [{"label": "1", "colour": "#000003"}]},
        {"id": "Q0003", "clip": "clips/Q0003.mp4", "seconds": 2.0, "in": [{"label": "A", "colour": "#000001"}], "out": [{"label": "1", "colour": "#000003"}]},
    ]}


def key():
    return {"meta": dict(META), "questions": [
        {"id": "Q0001", "in": [{"label": "A", "track": 1}, {"label": "B", "track": 2}], "out": [{"label": "1", "track": 1}, {"label": "2", "track": 2}]},
        {"id": "Q0002", "in": [{"label": "A", "track": 3}], "out": [{"label": "1", "track": 4}]},
        {"id": "Q0003", "in": [{"label": "A", "track": 5}], "out": [{"label": "1", "track": 5}]},
    ]}


MODEL = {"answers": {"Q0001": {"A": "2", "B": "1"}, "Q0002": {"A": "unclear"}}, "details": {"Q0001": {"confidence": "high", "note": "swap"}, "Q0002": {"confidence": "low", "note": "?"}}}


def test_flags_and_prefill():
    data = page.build_data(clips_data(), key(), MODEL, scenes={"Q0001": {"scene": "food"}, "Q0002": {"scene": "open"}, "Q0003": {"scene": "maze"}})
    q1, q2, q3 = data["questions"]
    assert q1["flags"] == ["high", "tracker", "food"] and q1["model"] == {"map": {"A": "2", "B": "1"}, "note": "swap"}
    assert q2["flags"] == ["unclear", "low"]  # unclear is never counted as disagreeing with the tracker
    assert q3["flags"] == ["no_model"] and "model" not in q3
    assert "verify" not in json.dumps(data)


def test_no_model_page():
    data = page.build_data(clips_data(), key(), None)
    assert all(q["flags"] == ["no_model"] for q in data["questions"])


def test_merge_precedence():
    data = page.build_data(clips_data(), key(), MODEL)
    answers = {
        "Q0001": {"map": {"A": "1", "B": "2"}, "confirmed": True, "verdict": "right"},
        "Q0002": {"map": {"A": "1"}, "confirmed": False, "verdict": "wrong"},
    }
    result = merge.merge(data, answers)["answers"]
    assert result["Q0001"] == {"map": {"A": "1", "B": "2"}, "source": "human", "still_unsure": False}
    assert result["Q0002"]["source"] == "human_marked_wrong_not_fixed"
    assert result["Q0003"] == {"map": {}, "source": "none", "still_unsure": False}
    data = page.build_data(clips_data(), key(), {"answers": {"Q0003": {"A": "1"}}, "details": {"Q0003": {"confidence": "high", "note": ""}}})
    assert merge.merge(data, {})["answers"]["Q0003"]["source"] == "model_first_pass"


def test_progress_formats_and_meta_check():
    snapshot = {"key": merge.page_key(META), "savedAt": "x", "state": {"index": 0, "filter": "all", "answers": {"Q0001": {"map": {"A": "1"}, "confirmed": True}}}}
    exported = {"meta": dict(META), "exportedAt": "x", "answers": {"Q0001": {"map": {"A": "1"}, "verdict": "right", "changed": False, "ms": 5}, "Q0002": {"map": {"A": "gone"}, "verdict": "wrong"}}}
    assert merge.progress_answers(snapshot)["Q0001"]["confirmed"]
    converted = merge.progress_answers(exported)
    assert converted["Q0001"]["confirmed"] and not converted["Q0002"]["confirmed"] and converted["Q0002"]["verdict"] == "wrong"
    merge.check_meta(snapshot, META)
    with pytest.raises(ValueError):
        merge.check_meta(dict(snapshot, key="gold_check_other_x_seed1"), META)
    with pytest.raises(ValueError):
        merge.check_meta(dict(exported, meta=dict(META, seed=4)), META)


def test_legacy_review_proposal_and_unsure():
    data = page.build_data(clips_data(), key(), MODEL)
    verified = {"answers": {"Q0001": {"A": {"verdict": "ok", "answer": "2"}, "B": {"verdict": "wrong", "answer": "2"}}},
                "details": {"Q0001": {"confidence": "medium", "note": "n"}}}
    rows = page.add_legacy_review(data, verified)
    q1, q2, _ = data["questions"]
    # the correction B->2 collides with the kept A->2: the correction wins, A becomes unclear
    assert q1["proposal"] == {"A": "unclear", "B": "2"}
    assert "verify_wrong" in q1["flags"] and "still_unsure" in q1["flags"]
    assert "no_verify" in q2["flags"] and "still_unsure" in q2["flags"]
    assert {r["id"] for r in rows} == {"Q0001", "Q0002", "Q0003"}
    assert legacy.proposal({"in": []}, None) is None
    result = merge.merge(data, {})["answers"]
    assert result["Q0001"]["source"] == "model_verified" and result["Q0002"]["source"] == "model_first_pass"


def test_page_command(tmp_path, work):
    # a page without clips rendered: fake render dir with data.js only
    from idgold.fileio import read_json, write_js

    key_ = read_json(work / "questions" / "questions_key.json")
    render_dir = tmp_path / "render"
    (render_dir / "clips").mkdir(parents=True)
    write_js(render_dir / "data.js", "GOLD", {"meta": key_["meta"], "questions": [{"id": q["id"], "clip": f"clips/{q['id']}.mp4", "seconds": 1.0, "in": [{"label": i["label"], "colour": "#ffffff"} for i in q["in"]], "out": [{"label": o["label"], "colour": "#ffffff"} for o in q["out"]]} for q in key_["questions"]]})
    out = tmp_path / "page"
    page.run(Namespace(render=render_dir, questions=work / "questions", frames=work / "frames", scenes=work / "scenes", model=None, legacy_review=None, copy_clips=False, out=out))
    assert (out / "index.html").exists() and (out / "frames.js").exists() and (out / "clips").is_symlink()
    summary = read_json(out / "summary.json")
    assert summary["with_model"] == 0 and summary["questions"] == 2


def test_cli_registers_every_command():
    parser = cli.build_parser()
    names = set(parser._subparsers._group_actions[0].choices)
    assert {"segment", "questions", "render", "scenes", "frames", "page", "merge"} <= names
