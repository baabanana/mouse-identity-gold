"""Answers from RFID (docs/0003): the direct rule, following tracks through human answers, tags -> answers, the
`rfid` verdict in the progress file and in merge / metrics / chain, the time range of metrics and `idgold coverage`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from idgold import chain, coverage, merge, metrics, rfid, state

F0 = 1000          # first frame of the synthetic window; 30 frames = 1 s


def item(label, track, first, last):
    return {"label": label, "track": track, "from": first, "to": last}


def window(questions, anchors, contacts=None, extent=None):
    """A Window without files: anchors {track: [(frame, tag)]}, contacts {track: [(a, b)]}, extent {track: (a, b)}."""
    tracks = {i["track"] for q in questions for side in ("in", "out") for i in q[side]} | set(anchors)
    extent = dict(extent or {})
    for t in tracks:
        extent.setdefault(t, (F0, F0 + 30 * 600))
    return rfid.Window(questions, {"f0": F0, "f1": F0 + 30 * 600}, {t: sorted((f, tag, 3, 5) for f, tag in a) for t, a in anchors.items()},
                       {t: sorted(c) for t, c in (contacts or {}).items()}, extent)


def gap(qid, lo, hi, letter_track, number_track, letters="A"):
    return {"id": qid, "kind": "gap", "lo": lo, "hi": hi, "in": [item(letters, letter_track, lo, lo + 19)], "out": [item("1", number_track, hi - 19, hi)]}


# ---------------------------------------------------------------- the direct rule

def test_direct_rule_takes_the_nearest_read_on_the_same_track_within_n_seconds_without_contact():
    q = gap("Q0001", 2000, 2120, 10, 11)
    win = window([q], {10: [(1500, "T1"), (1990, "T1"), (2050, "T1")], 11: [(2130, "T1"), (2700, "T2")]})
    a = rfid.direct(win, q, "in", q["in"][0])
    assert a["tag"] == "T1" and a["frame"] == 2050 and a["dt"] == pytest.approx(-70 / 30, abs=0.05) and a["rule"] == "direct"
    n = rfid.direct(win, q, "out", q["out"][0])
    assert n["tag"] == "T1" and n["frame"] == 2130 and n["dt"] == pytest.approx(130 / 30, abs=0.05)
    far = window([q], {10: [(2120 - 30 * 21, "T9")], 11: [(2000 + 30 * 21, "T9")]})     # 21 s away: too far for N = 20
    assert rfid.direct(far, q, "in", q["in"][0]) is None and rfid.direct(far, q, "out", q["out"][0]) is None
    assert rfid.direct(far, q, "in", q["in"][0], seconds=25)["tag"] == "T9"               # N is a parameter
    blocked = window([q], {10: [(1900, "T1")]}, contacts={10: [(1950, 1960)]})           # a contact between read and letter
    assert rfid.direct(blocked, q, "in", q["in"][0]) is None


def test_tags_to_answers():
    assert rfid.decide({"A": "T1"}, {"1": "T1"}) == ({"A": "1"}, {})
    assert rfid.decide({"A": "T1"}, {"1": "T2"}) == ({"A": "gone"}, {})                    # every number known, none is T1
    answer, why = rfid.decide({"A": "T1"}, {"1": None})                                    # the number might be A
    assert answer == {"A": "unclear"} and "有数字没有读数" in why["A"]
    answer, why = rfid.decide({"A": None}, {"1": "T1"})
    assert answer == {"A": "unclear"} and "对不上任何字母" in why["A"]
    answer, _ = rfid.decide({"A": "T1", "B": "T1"}, {"1": "T1", "2": "T2"})                # two letters, one tag
    assert answer == {"A": "unclear", "B": "unclear"}
    answer, _ = rfid.decide({"A": "T1", "B": "T3"}, {"1": "T1", "2": "T1"})                # two numbers, one tag
    assert answer == {"A": "unclear", "B": "gone"}
    assert rfid.decide({"A": "T1", "B": "T2", "C": "T3"}, {"1": "T2", "2": "T1"})[0] == {"A": "2", "B": "1", "C": "gone"}


# ---------------------------------------------------------------- following tracks through human answers

def following_case():
    """Q0001 (contact, track 50 stays itself): its letter A on 50 has a read before the contact. Q0002 (gap) later on
    track 50: no read within 20 s and the contact is in between, so only following through Q0001 finds it."""
    q1 = {"id": "Q0001", "kind": "contact", "lo": 3000, "hi": 3150, "in": [item("A", 50, 3000, 3019), item("B", 52, 3000, 3019)],
          "out": [item("1", 50, 3131, 3150), item("2", 52, 3131, 3150)]}
    q2 = gap("Q0002", 4500, 4620, 50, 51)
    anchors = {50: [(2950, "TV")], 51: [(4650, "TV")], 52: [(2900, "TW")]}
    contacts = {50: [(3030, 3120)], 52: [(3030, 3120)]}
    return [q1, q2], anchors, contacts


def test_following_crosses_a_contact_only_through_a_human_answer_and_keeps_the_path():
    questions, anchors, contacts = following_case()
    win = window(questions, anchors, contacts, extent={50: (2800, 4600), 51: (4600, 5000), 52: (2800, 3500)})
    q2 = questions[1]
    assert rfid.direct(win, q2, "in", q2["in"][0]) is None                                # the read is 52 s back, past the contact
    links = rfid.Links(win, {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"}})
    read = rfid.follow(win, links, q2, "in", q2["in"][0])
    assert read["tag"] == "TV" and read["rule"] == "follow"
    assert [step["item"] for step in read["path"]] == ["Q0002:in:A", "Q0001:out:1", "Q0001:in:A"]
    assert [step["via"] for step in read["path"]] == ["start", "continuity", "gold"]
    result = rfid.evaluate(win, q2, 20, links)
    assert result["answer"] == {"A": "1"} and result["in"]["A"]["read"]["rule"] == "follow" and result["out"]["1"]["read"]["rule"] == "direct"

    swapped = rfid.Links(win, {"Q0001": {"map": {"A": "2", "B": "1"}, "source": "human"}})  # the person says they swapped
    assert rfid.follow(win, swapped, q2, "in", q2["in"][0])["tag"] == "TW"

    unconfirmed = rfid.Links(win, {})
    stopped = rfid.follow(win, unconfirmed, q2, "in", q2["in"][0])
    assert stopped["tag"] is None and "Q0001 还没有人确认" in stopped["stopped"]["reason"]
    gone = rfid.Links(win, {"Q0001": {"map": {"A": "gone", "B": "2"}, "source": "human"}})
    assert "人答的是“gone”" in rfid.follow(win, gone, q2, "in", q2["in"][0])["stopped"]["reason"]
    result = rfid.evaluate(win, q2, 20, unconfirmed)
    assert result["answer"] == {"A": "unclear"} and result["in"]["A"]["same_track_any"]["tag"] == "TV"   # shown, not used


def test_a_contact_no_question_covers_stops_the_following():
    questions, anchors, contacts = following_case()
    contacts[50] = contacts[50] + [(4000, 4010)]                                          # between Q0001 and Q0002, no question
    win = window(questions, anchors, contacts, extent={50: (2800, 4600), 51: (4600, 5000), 52: (2800, 3500)})
    links = rfid.Links(win, {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"}})
    read = rfid.follow(win, links, questions[1], "in", questions[1]["in"][0])
    assert read["tag"] is None and "有一段接触，没有题覆盖" in read["stopped"]["reason"]


def test_page_evidence_and_the_command(tmp_path, capsys):
    seg = tmp_path / "segments"
    seg.mkdir()
    q = gap("Q0001", 2000, 2120, 10, 11)
    q2 = gap("Q0002", 6000, 6120, 20, 21)
    (tmp_path / "questions_key.json").write_text(json.dumps({"meta": {"f0": F0, "f1": F0 + 18000, "seed": 1}, "questions": [q, q2]}), encoding="utf-8")
    pd.DataFrame([{"tag": "T1", "second": 0, "frame_id": 2050, "track_id": 10, "segment": "S1", "d": 1, "cluster_reads": 4, "total": 6},
                  {"tag": "T1", "second": 0, "frame_id": 2130, "track_id": 11, "segment": "S2", "d": 1, "cluster_reads": 3, "total": 5}]).to_csv(seg / "anchors.csv", index=False)
    (seg / "segments.json").write_text(json.dumps({"events": [], "segments": []}), encoding="utf-8")
    rows = [{"frame_id": f, "track_id": t} for t, (a, b) in {10: (1900, 2100), 11: (2110, 2300), 20: (5900, 6100), 21: (6110, 6300)}.items() for f in (a, b)]
    pd.DataFrame(rows).to_csv(seg / "tracks_window.csv", index=False)
    pd.DataFrame({"frame_id": range(F0, F0 + 7000), "time": [1e9 + (f - F0) / 30 for f in range(F0, F0 + 7000)]}).to_csv(seg / "frames_window.csv", index=False)
    page = tmp_path / "page"
    page.mkdir()
    parser = argparse.ArgumentParser(prog="idgold")
    rfid.add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["rfid", "--segments", str(seg), "--questions", str(tmp_path / "questions_key.json"), "--js", str(page / "rfid.js")])
    assert args.func(args) == 0
    text = (page / "rfid.js").read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert data["seconds"] == 20 and set(data["questions"]) == {"Q0001"}                  # Q0002 has no read at all
    assert data["questions"]["Q0001"]["answer"] == {"A": "1"} and data["questions"]["Q0001"]["in"]["A"]["tag"] == "T1"
    assert args.func(args) == 2                                                          # never overwritten silently
    report = tmp_path / "report.json"
    args = parser.parse_args(["rfid", "--segments", str(seg), "--questions", str(tmp_path / "questions_key.json"), "--ids", "Q0002", "--report", str(report)])
    assert args.func(args) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["questions"][0]["answer"] == {"A": "unclear"}
    assert "Q0002 gap" in capsys.readouterr().out


# ---------------------------------------------------------------- the verdict in the files and the tools

RFID_RECORD = {"map": {"A": "gone"}, "confirmed": False, "verdict": "rfid", "ms": 0, "v": 1, "by": "rfid-auto", "at": "t", "note": rfid.AUTO_NOTE}


def test_an_rfid_answer_is_kept_but_is_not_a_confirmation():
    assert state.content_of(RFID_RECORD) == {"state": "rfid", "map": {"A": "gone"}}
    assert state.status_of(RFID_RECORD) == "rfid"
    snap = {"key": "k", "state": {"answers": {"Q1": RFID_RECORD, "Q2": {"map": {"A": "1"}, "confirmed": True, "verdict": "right"}}}}
    assert state.summary(snap) == {"confirmed": 1, "wrong": 0, "changed": 0, "ms_total": 0, "rfid": 1}
    assert "rfid" not in state.summary({"state": {"answers": {}}})                         # unchanged output without any
    good, bad = state.check_changes({"Q1": {"base": 0, "record": {"map": {"A": "gone"}, "confirmed": False, "verdict": "rfid", "note": rfid.AUTO_NOTE}}})
    out, results, _, _ = state.apply_changes({"key": "k", "state": {"answers": {}}}, good, by="rfid-auto", at="t")
    stored = out["state"]["answers"]["Q1"]
    assert results["Q1"]["status"] == "saved" and stored["verdict"] == "rfid" and stored["confirmed"] is False and stored["note"] == rfid.AUTO_NOTE
    assert state.check_changes({"Q1": {"base": 0, "record": {"map": {}, "note": "x" * 301}}})[1]       # a note has a limit


def test_overview_lists_rfid_only_when_there_is_some():
    questions = [{"id": "Q1", "flags": []}, {"id": "Q2", "flags": []}]
    without = state.overview({"state": {"answers": {}}}, questions)
    assert "rfid" not in without["counts"] and "rfid" not in without["ids"]
    with_rfid = state.overview({"state": {"answers": {"Q1": RFID_RECORD}}}, questions)
    assert with_rfid["counts"]["rfid"] == 1 and with_rfid["ids"]["rfid"] == ["Q1"] and with_rfid["confirmed"] == 0


def test_merge_gives_source_rfid_and_metrics_leave_it_out_unless_asked():
    data = {"meta": {"session": "s", "hour": "h", "seed": 1}, "questions": [{"id": "Q1", "flags": [], "model": {"map": {"A": "1"}}}]}
    merged = merge.merge(data, {"Q1": RFID_RECORD})
    assert merged["answers"]["Q1"] == {"map": {"A": "gone"}, "source": "rfid", "still_unsure": False}
    questions = [{"id": "Q1", "kind": "gap", "lo": 0, "hi": 10, "group": [1, 2], "in": [{"label": "A", "track": 1, "from": 0, "to": 2}], "out": [{"label": "1", "track": 2, "from": 8, "to": 10}]}]
    result, _ = metrics.compute(questions, merged["answers"], ["human"])
    assert result["meta"]["provisional"] is False and result["inputs"]["excluded_by_source"] == {"rfid": 1}
    result, letters = metrics.compute(questions, merged["answers"], ["human", "rfid"])
    assert result["meta"]["provisional"] is True and letters[0]["provisional"] == "yes"


def test_chain_marks_links_that_come_from_rfid():
    questions, _, contacts = following_case()
    answers = {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"}, "Q0002": {"map": {"A": "1"}, "source": "rfid"}}
    built = chain.build(questions, answers, ["human", "rfid"], contacts, {50: (2800, 4600), 51: (4600, 5000), 52: (2800, 3500)})
    sources = {(link["a"], link["b"]): link.get("source") for link in built["links"] if link["type"] == "gold"}
    assert sources[("Q0002:in:A", "Q0002:out:1")] == "rfid" and sources[("Q0001:in:A", "Q0001:out:1")] == "human"
    assert built["stats"]["gold_links_by_source"] == {"human": 2, "rfid": 1}
    human_only = chain.build(questions, answers, ["human"], contacts, {50: (2800, 4600), 51: (4600, 5000), 52: (2800, 3500)})
    assert human_only["stats"]["gold_links_by_source"] == {"human": 2}


# ---------------------------------------------------------------- time range and coverage

def timed_questions():
    """Q1 0-5 s, Q2 10-15 s, Q3 20-25 s, Q4 30-35 s (30 fps from F0)."""
    out = []
    for n, start in enumerate((0, 10, 20, 30), start=1):
        lo, hi = F0 + 30 * start, F0 + 30 * (start + 5)
        out.append({"id": f"Q{n}", "kind": "contact", "lo": lo, "hi": hi, "in": [], "out": []})
    return out


def test_parse_time_and_the_metrics_time_range():
    assert coverage.parse_time("75") == 75 and coverage.parse_time("1:15") == 75 and coverage.parse_time("1:15.5") == 75.5
    for bad in ("x", "1:75", "-3"):
        with pytest.raises(ValueError):
            coverage.parse_time(bad)
    questions = timed_questions()
    answers = {"Q1": {"source": "human"}, "Q2": {"source": "rfid"}, "Q3": {"source": "model_first_pass"}}
    kept, span = metrics.time_filter(questions, {"f0": F0}, answers, None, "0:08", "26")
    assert [q["id"] for q in kept] == ["Q2", "Q3"] and span["by_source"] == {"model_first_pass": 1, "rfid": 1}
    assert span["text"] == "0:08.0–0:26.0" and span["times"] == "30 fps"
    kept, _ = metrics.time_filter(questions, {"f0": F0}, answers, None, None, "0:12")    # Q2 ends at 15 s: not inside
    assert [q["id"] for q in kept] == ["Q1"]
    with pytest.raises(SystemExit):
        metrics.time_filter(questions, {"f0": F0}, answers, None, "30", "10")


def test_coverage_from_zero_and_longest_stretches_for_both_scopes():
    key = timed_questions()
    page = [{"id": "Q1", "flags": ["tracker"], "model": {}}, {"id": "Q2", "flags": ["high"], "model": {}},
            {"id": "Q3", "flags": ["tracker"], "model": {}}, {"id": "Q4", "flags": ["high"], "model": {}}]
    snap = {"state": {"answers": {"Q1": {"confirmed": True, "map": {}}, "Q3": RFID_RECORD, "Q4": {"verdict": "wrong", "map": {}, "confirmed": False}}}}
    meta = {"f0": F0, "f1": F0 + 30 * 40}
    result = coverage.compute(key, meta, page, snap, {}, top=3)
    everything, important = result["scopes"]
    assert everything["answered"] == 2 and everything["from_start"]["to"] == 10 and everything["from_start"]["stopped_by"]["id"] == "Q2"
    assert [s["text"] for s in everything["longest"]] == ["0:15.0–0:30.0", "0:00.0–0:10.0", "0:35.0–0:40.0"]   # longest first
    assert important["questions"] == 2 and important["from_start"]["to"] == 40 and important["from_start"]["stopped_by"] is None   # Q2, Q4 do not count
    snap["state"]["answers"]["Q2"] = {"confirmed": True, "map": {}}
    result = coverage.compute(key, meta, page, snap, {}, top=3)
    assert result["scopes"][0]["from_start"]["to"] == 30 and result["scopes"][0]["from_start"]["stopped_by"] == {"id": "Q4", "from": 30.0, "status": "wrong"}
