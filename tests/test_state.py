"""Progress files: formats, normalisation, merge rule, summary, atomic save with history, `idgold state` commands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from idgold import state

META = {"session": "sess1", "hour": "2026-01-02_03h", "f0": 0, "f1": 99, "seed": 7}
KEY = "gold_check_sess1_2026-01-02_03h_seed7"


def record(confirmed=True, changed=False, ms=1000, verdict=None, **extra):
    rec = {"map": {"A": "1"}, "ms": ms, "confirmed": confirmed, "changed": changed}
    if verdict is not None:
        rec["verdict"] = verdict
    rec.update(extra)
    return rec


def snapshot(answers, key=KEY, index=0, filter_="all", **extra):
    return {"key": key, "savedAt": "2026-01-02T03:04:05.000Z", "state": {"index": index, "filter": filter_, "answers": answers}, **extra}


def export_file(answers, meta=META, **extra):
    return {"meta": meta, "exportedAt": "2026-01-02T03:04:05.000Z", "answers": answers, **extra}


def write(path: Path, value) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def make_page(tmp_path: Path, meta=META, ids=("Q0001", "Q0002", "Q0003", "Q0004")) -> Path:
    page = tmp_path / "page"
    page.mkdir()
    questions = [{"id": qid, "clip": f"clips/{qid}.mp4"} for qid in ids]
    (page / "data.js").write_text("window.GOLD = " + json.dumps({"meta": meta, "questions": questions}) + ";\n", encoding="utf-8")
    return page


def run_cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="idgold")
    state.add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["state", *argv])
    return int(args.func(args) or 0)


# ---------------------------------------------------------------- keys

def test_key_for_matches_the_old_page_key():
    assert state.key_for(META) == KEY
    assert state.key_for(META, "blind") == KEY + "_blind"
    with pytest.raises(ValueError):
        state.key_for(META, "other")
    with pytest.raises(state.StateError):
        state.key_for({"session": "x"})


def test_meta_matches_compares_session_hour_seed_as_text():
    assert state.meta_matches(META, {**META, "seed": "7", "f0": 5})
    assert not state.meta_matches(META, {**META, "seed": 8})
    assert not state.meta_matches(META, {"session": "sess1", "hour": META["hour"]})


# ---------------------------------------------------------------- formats

def test_load_any_reads_a_snapshot_and_keeps_every_record(tmp_path):
    answers = {"Q0001": record(verdict="right"), "Q0002": record(confirmed=False)}
    loaded = state.load_any(write(tmp_path / "s.json", snapshot(answers, index=5, filter_="wrong", rev=3)))
    assert loaded["key"] == KEY
    assert loaded["state"]["index"] == 5 and loaded["state"]["filter"] == "wrong"
    assert loaded["rev"] == 3
    assert set(loaded["state"]["answers"]) == {"Q0001", "Q0002"}  # load does not normalise


def test_load_any_converts_an_export_right_means_confirmed(tmp_path):
    export = export_file({
        "Q0001": {"map": {"A": "1"}, "model": {"A": "1"}, "verify": None, "proposal": None, "verdict": "right", "changed": True, "ms": 1200},
        "Q0002": {"map": {"A": "2"}, "model": None, "verify": None, "proposal": None, "verdict": "wrong", "changed": False, "ms": 800},
    })
    loaded = state.load_any(write(tmp_path / "e.json", export))
    assert loaded["key"] == KEY
    answers = loaded["state"]["answers"]
    assert answers["Q0001"] == {"map": {"A": "1"}, "ms": 1200, "confirmed": True, "changed": True, "verdict": "right"}
    assert answers["Q0002"]["confirmed"] is False and answers["Q0002"]["verdict"] == "wrong"
    assert state.summary(loaded) == {"confirmed": 1, "wrong": 1, "changed": 1, "ms_total": 2000}


def test_blind_export_gets_the_blind_key(tmp_path):
    loaded = state.load_any(write(tmp_path / "e.json", export_file({}, mode="blind")))
    assert loaded["key"] == KEY + "_blind"


def test_load_any_refuses_other_files(tmp_path):
    with pytest.raises(state.StateError, match="not valid JSON"):
        state.load_any(write_text(tmp_path / "bad.json", "{nope"))
    with pytest.raises(state.StateError, match="unknown format"):
        state.load_any(write(tmp_path / "x.json", {"hello": 1}))
    with pytest.raises(state.StateError, match="not a JSON object"):
        state.load_any(write(tmp_path / "l.json", [1, 2]))


def write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_check_key_refuses_another_page_or_mode():
    state.check_key(snapshot({}), META)
    state.check_key(snapshot({}, key=KEY + "_blind"), META, "blind")
    with pytest.raises(state.StateError):
        state.check_key(snapshot({}), {**META, "seed": 8})
    with pytest.raises(state.StateError):
        state.check_key(snapshot({}), META, "blind")


# ---------------------------------------------------------------- pure operations

def test_normalize_drops_records_neither_confirmed_nor_wrong():
    answers = {
        "Q0001": record(verdict="right"),                       # confirmed
        "Q0002": record(confirmed=False, verdict="wrong"),      # marked wrong
        "Q0003": record(confirmed=False),                       # untouched prefill
        "Q0004": record(confirmed=False, verdict="right"),      # confirmed, then edited without confirming again
        "Q0005": "garbage",
    }
    original = snapshot(answers)
    normalised = state.normalize(original)
    assert set(normalised["state"]["answers"]) == {"Q0001", "Q0002"}
    assert set(original["state"]["answers"]) == set(answers)  # input untouched


def test_import_into_replaces_same_question_and_keeps_the_rest():
    current = snapshot({"Q0001": record(), "Q0002": record(confirmed=False, verdict="wrong"), "Q0003": record()}, index=2, filter_="wrong", rev=4)
    incoming = snapshot({"Q0001": record(confirmed=False, verdict="wrong"), "Q0004": record(changed=True), "Q0005": record(confirmed=False)}, index=99, filter_="all")
    merged = state.import_into(current, incoming)
    answers = merged["state"]["answers"]
    assert set(answers) == {"Q0001", "Q0002", "Q0003", "Q0004"}   # Q0005 is neither: dropped
    assert answers["Q0001"]["verdict"] == "wrong"                   # replaced by the incoming record
    assert answers["Q0003"]["confirmed"] is True                    # kept
    assert merged["state"]["index"] == 2 and merged["state"]["filter"] == "wrong"  # position stays as in current
    assert merged["rev"] == 4
    assert current["state"]["answers"]["Q0001"]["confirmed"] is True  # inputs untouched


def test_import_into_without_current_takes_the_incoming_position():
    merged = state.import_into(None, snapshot({"Q0001": record(), "Q0002": record(confirmed=False)}, index=3, filter_="important"))
    assert set(merged["state"]["answers"]) == {"Q0001"}
    assert merged["state"]["index"] == 3 and merged["state"]["filter"] == "important"


def test_import_into_refuses_another_key():
    with pytest.raises(state.StateError):
        state.import_into(snapshot({}), snapshot({}, key=KEY + "_blind"))


def test_summary_counts():
    answers = {
        "Q0001": record(changed=True, ms=1000),
        "Q0002": record(changed=False, ms=2000),
        "Q0003": record(confirmed=False, verdict="wrong", ms=500),
        "Q0004": record(confirmed=False, ms=99999),
    }
    assert state.summary(snapshot(answers)) == {"confirmed": 2, "wrong": 1, "changed": 1, "ms_total": 3500}
    assert state.summary(snapshot({})) == {"confirmed": 0, "wrong": 0, "changed": 0, "ms_total": 0}


# ---------------------------------------------------------------- files

def test_save_snapshot_increments_rev_writes_atomically_and_keeps_history(tmp_path):
    path = tmp_path / "work" / "state.json"
    first = state.save_snapshot(path, snapshot({"Q0001": record()}))
    second = state.save_snapshot(path, snapshot({"Q0001": record(), "Q0002": record()}))
    assert (first["rev"], second["rev"]) == (1, 2)
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["rev"] == 2 and set(on_disk["state"]["answers"]) == {"Q0001", "Q0002"}
    assert on_disk["savedAt"] != "2026-01-02T03:04:05.000Z"      # the writer stamps the time
    history = sorted(state.history_dir(path).iterdir())
    assert [p.name.rsplit("-", 1)[1] for p in history] == ["1.json", "2.json"]
    assert json.loads(history[0].read_text(encoding="utf-8"))["state"]["answers"].keys() == {"Q0001"}
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]  # no temporary files left behind
    assert state.read_snapshot(path)["rev"] == 2
    assert state.read_snapshot(tmp_path / "nothing.json") is None


def test_save_snapshot_refuses_a_stale_base_rev_and_leaves_the_file_alone(tmp_path):
    path = tmp_path / "state.json"
    state.save_snapshot(path, snapshot({"Q0001": record()}), base_rev=0)
    state.save_snapshot(path, snapshot({"Q0002": record()}), base_rev=1)
    with pytest.raises(state.RevConflict) as caught:
        state.save_snapshot(path, snapshot({"Q0003": record()}), base_rev=1)
    assert caught.value.current_rev == 2
    assert set(state.read_snapshot(path)["state"]["answers"]) == {"Q0002"}


def test_save_snapshot_keeps_a_copy_of_a_file_that_was_not_written_by_us(tmp_path):
    path = write(tmp_path / "old.json", snapshot({"Q0001": record()}))   # an old browser snapshot: no rev
    state.save_snapshot(path, snapshot({"Q0001": record(), "Q0002": record()}))
    names = [p.name for p in state.history_dir(path).iterdir()]
    assert any(n.endswith("-legacy.json") for n in names) and any(n.endswith("-1.json") for n in names)


def test_corrupt_state_file_is_never_overwritten(tmp_path):
    path = write_text(tmp_path / "state.json", "{broken")
    with pytest.raises(state.StateError):
        state.save_snapshot(path, snapshot({}))
    assert path.read_text(encoding="utf-8") == "{broken"


# ---------------------------------------------------------------- command line

def test_cli_import_snapshot_counts_and_drops(tmp_path, capsys):
    page = make_page(tmp_path)
    answers = {
        "Q0001": record(changed=True),
        "Q0002": record(confirmed=False, verdict="wrong"),
        "Q0003": record(confirmed=False),     # neither: dropped
        "Q9999": record(),                    # not a question of this page: ignored
    }
    src = write(tmp_path / "check_state.json", snapshot(answers, index=4))   # index past the last question
    out = tmp_path / "state.json"
    assert run_cli("import", str(src), "--page", str(page), "--out", str(out)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records_in_file"] == 4 and report["dropped_neither_confirmed_nor_wrong"] == 1 and report["ignored_unknown_question_ids"] == 1
    assert report["imported"] == {"confirmed": 1, "wrong": 1, "changed": 1, "ms_total": 2000}
    saved = state.read_snapshot(out)
    assert saved["rev"] == 1 and saved["key"] == KEY and saved["state"]["index"] == 0
    assert set(saved["state"]["answers"]) == {"Q0001", "Q0002"}
    assert run_cli("summary", str(out)) == 0
    assert json.loads(capsys.readouterr().out) == {"confirmed": 1, "wrong": 1, "changed": 1, "ms_total": 2000}


def test_cli_import_export_file(tmp_path, capsys):
    page = make_page(tmp_path)
    src = write(tmp_path / "result.json", export_file({"Q0001": {"map": {"A": "1"}, "verdict": "right", "changed": False, "ms": 10}, "Q0002": {"map": {"A": "2"}, "verdict": "wrong", "changed": False, "ms": 20}}))
    out = tmp_path / "state.json"
    assert run_cli("import", str(src), "--page", str(page), "--out", str(out)) == 0
    assert state.summary(state.read_snapshot(out)) == {"confirmed": 1, "wrong": 1, "changed": 0, "ms_total": 30}


def test_cli_import_refuses_a_file_of_another_page(tmp_path, capsys):
    page = make_page(tmp_path)
    out = tmp_path / "state.json"
    for other in (snapshot({}, key="gold_check_other_2026-01-02_03h_seed7"), snapshot({}, key=KEY + "_blind"), export_file({}, meta={**META, "seed": 8})):
        src = write(tmp_path / "other.json", other)
        assert run_cli("import", str(src), "--page", str(page), "--out", str(out), "--force") == 2
    assert not out.exists()
    assert "refused" in capsys.readouterr().err


def test_cli_import_does_not_overwrite_unless_asked(tmp_path, capsys):
    page = make_page(tmp_path)
    out = tmp_path / "state.json"
    first = write(tmp_path / "first.json", snapshot({"Q0001": record(), "Q0002": record()}))
    second = write(tmp_path / "second.json", snapshot({"Q0002": record(confirmed=False, verdict="wrong"), "Q0003": record()}))
    assert run_cli("import", str(first), "--page", str(page), "--out", str(out)) == 0
    capsys.readouterr()
    before = out.read_text(encoding="utf-8")
    assert run_cli("import", str(second), "--page", str(page), "--out", str(out)) == 2     # refused
    assert out.read_text(encoding="utf-8") == before

    assert run_cli("import", str(second), "--page", str(page), "--out", str(out), "--into") == 0   # merge: same question replaced
    capsys.readouterr()
    merged = state.read_snapshot(out)
    assert merged["rev"] == 2 and set(merged["state"]["answers"]) == {"Q0001", "Q0002", "Q0003"}
    assert merged["state"]["answers"]["Q0002"]["verdict"] == "wrong"

    assert run_cli("import", str(first), "--page", str(page), "--out", str(out), "--force") == 0   # replace; the old file stays in history
    capsys.readouterr()
    replaced = state.read_snapshot(out)
    assert replaced["rev"] == 3 and set(replaced["state"]["answers"]) == {"Q0001", "Q0002"}
    assert any(p.name.endswith("-replaced.json") for p in state.history_dir(out).iterdir())


def test_cli_import_blind(tmp_path, capsys):
    page = make_page(tmp_path)
    out = tmp_path / "state.blind.json"
    src = write(tmp_path / "b.json", snapshot({"Q0001": record()}, key=KEY + "_blind"))
    assert run_cli("import", str(src), "--page", str(page), "--out", str(out)) == 2      # main page refuses blind progress
    assert run_cli("import", str(src), "--page", str(page), "--out", str(out), "--blind") == 0
    assert state.read_snapshot(out)["key"] == KEY + "_blind"


def test_cli_summary_prints_json(tmp_path, capsys):
    path = write(tmp_path / "s.json", snapshot({"Q0001": record(changed=True, ms=5), "Q0002": record(confirmed=False, verdict="wrong", ms=7)}))
    assert run_cli("summary", str(path)) == 0
    assert json.loads(capsys.readouterr().out) == {"confirmed": 1, "wrong": 1, "changed": 1, "ms_total": 12}


# ---------------------------------------------------------------- overview (the check page's overview, same rules)

def q(qid, flags=(), model=True, verify=False):
    out = {"id": qid, "flags": list(flags)}
    if model:
        out["model"] = {"map": {"A": "1"}, "note": ""}
    if verify:
        out["verify"] = {"map": {}, "note": ""}
    return out


def test_status_of_precedence():
    assert state.status_of(None) == "todo"
    assert state.status_of(record(confirmed=False)) == "todo"                                   # seen, not confirmed
    assert state.status_of(record(confirmed=False, verdict="wrong")) == "wrong"
    assert state.status_of(record(changed=False)) == "same"
    assert state.status_of(record(changed=True)) == "changed"
    assert state.status_of(record(changed=True, map={"A": "unclear", "B": "2"})) == "unclear"    # unclear wins over changed
    assert state.status_of(record(verdict="wrong")) == "same"                                     # confirmed wins, like summary()


def test_overview_counts_positions_and_categories():
    questions = [q("Q0001", ["high"]), q("Q0002", ["low", "tracker"]), q("Q0003", ["medium", "food"]), q("Q0004", ["high"]), q("Q0005", ["no_model"], model=False)]
    snap = snapshot({
        "Q0001": record(), "Q0002": record(changed=True), "Q0003": record(confirmed=False, verdict="wrong"),
        "Q0004": record(map={"A": "unclear"}), "Q0099": record(),                                      # not a question of the page: ignored
    })
    out = state.overview(snap, questions)
    assert out["total"] == 5 and out["confirmed"] == 3 and out["mode"] == "main"
    assert out["counts"] == {"same": 1, "changed": 1, "unclear": 1, "wrong": 1, "todo": 1}
    assert out["segments"] == {"same": [1], "changed": [2], "unclear": [4], "wrong": [3], "todo": [5]}
    assert out["ids"]["todo"] == ["Q0005"]
    cats = {c["key"]: c for c in out["categories"]}
    assert [c["key"] for c in out["categories"]] == ["important", "other", "high", "medium", "low", "no_model", "tracker", "food"]   # only kinds the page has
    assert cats["important"]["total"] == 3 and cats["important"]["confirmed"] == 1               # Q0002, Q0003 (food), Q0005 (no_model)
    assert cats["other"]["total"] == 2 and cats["other"]["confirmed"] == 2
    assert cats["high"] == {"key": "high", "label": "模型把握高", "total": 2, "confirmed": 2, "counts": {"same": 1, "changed": 0, "unclear": 1, "wrong": 0, "todo": 0}}
    assert cats["food"]["counts"]["wrong"] == 1


def test_overview_hides_model_flags_without_model_answers_and_review_flags_without_review():
    no_model = [q("Q0001", ["no_model"], model=False), q("Q0002", ["no_model", "food"], model=False)]
    out = state.overview(None, no_model)
    assert [c["key"] for c in out["categories"]] == ["important", "other", "food"]   # no_model is not shown (the page hides it too)
    assert out["counts"]["todo"] == 2 and out["confirmed"] == 0
    review = [q("Q0001", ["high", "verify_ok"]), q("Q0002", ["high", "still_unsure"])]
    assert "verify_ok" not in [c["key"] for c in state.overview(None, review)["categories"]]
    review[0]["verify"] = {"map": {}, "note": ""}
    keys = [c["key"] for c in state.overview(None, review)["categories"]]
    assert keys == ["important", "other", "high", "verify_ok", "still_unsure"]
    assert [c["key"] for c in state.overview(None, [q("Q0001", ["high"])])["categories"]] == ["high"]   # nothing important: no important / other


def test_overview_blind_uses_the_blind_questions_in_page_order_and_no_categories():
    questions = [q("Q0001", ["low"]), q("Q0002", ["low"]), q("Q0003", ["high"])]
    snap = snapshot({"Q0003": record(), "Q0001": record(confirmed=False, verdict="wrong")}, key=KEY + "_blind")
    out = state.overview(snap, questions, blind_ids=["Q0003", "Q0001"])
    assert out["mode"] == "blind" and out["total"] == 2 and out["categories"] == []
    assert out["segments"] == {"same": [2], "changed": [], "unclear": [], "wrong": [1], "todo": []}   # page order: Q0001, Q0003


def test_ranges():
    assert state.ranges([]) == "" and state.ranges([5]) == "5"
    assert state.ranges([9, 1, 2, 3, 7, 10]) == "1-3,7,9-10"


def test_flag_tables_match_the_page():
    """The overview rules exist twice (page JavaScript and Python): the tables they use must be the same."""
    import re
    from idgold import page as page_module
    html = (Path(page_module.WEB) / "index.html").read_text(encoding="utf-8")

    def js_value(name):
        match = re.search(r"const " + name + r" = (.+?);\n", html)
        assert match, name
        return json.loads(re.sub(r"(\w+):", r'"\1":', match.group(1)) if match.group(1).startswith("{") else match.group(1))

    badges = js_value("BADGES")
    assert {flag: tuple(v) for flag, v in badges.items()} == state.FLAGS
    assert tuple(js_value("MODEL_FLAGS")) == state.MODEL_FLAGS and tuple(js_value("REVIEW_FLAGS")) == state.REVIEW_FLAGS
    assert tuple(js_value("CATEGORY_ORDER")) == state.CATEGORY_ORDER and tuple(js_value("STATUS_ORDER")) == state.STATUSES
    assert set(page_module.IMPORTANT) == {flag for flag, (_, important) in state.FLAGS.items() if important}


def test_cli_overview_prints_ranges_reads_blind_and_refuses_other_pages(tmp_path, capsys):
    page = make_page(tmp_path)
    (page / "blind.js").write_text('window.GOLD_BLIND = {"ids": ["Q0002", "Q0004"]};\n', encoding="utf-8")
    main = write(tmp_path / "state.json", snapshot({"Q0001": record(), "Q0002": record(), "Q0004": record(confirmed=False, verdict="wrong")}, rev=3))
    before = main.read_bytes()
    assert run_cli("overview", str(main), "--page", str(page)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["segments"] == {"same": "1-2", "changed": "", "unclear": "", "wrong": "4", "todo": "3"} and out["state_file"]["rev"] == 3
    assert "ids" not in out and main.read_bytes() == before                                     # read only
    assert run_cli("overview", str(main), "--page", str(page), "--ids") == 0
    assert json.loads(capsys.readouterr().out)["ids"]["wrong"] == ["Q0004"]
    assert run_cli("overview", str(main), "--page", str(page), "--blind") == 2                   # main progress is not blind progress
    missing = tmp_path / "state.blind.json"
    assert run_cli("overview", str(missing), "--page", str(page), "--blind") == 0               # no blind progress yet: all not seen
    out = json.loads(capsys.readouterr().out)
    assert out["total"] == 2 and out["counts"]["todo"] == 2 and out["state_file"]["missing"] is True and not missing.exists()
