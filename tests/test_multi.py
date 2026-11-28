"""Several people at once (docs/0002-multi-annotator.md): per-question merge, the old-page rule, presence and claims,
many concurrent saves, and the other tools reading the new fields."""
from __future__ import annotations

import argparse
import json
import random
import threading
from pathlib import Path

import pytest

from idgold import blind, merge
from idgold import server as gold_server
from idgold import state

from test_server import KEY, META, call, get_state, page, post, running, snap  # noqa: F401  (fixtures)

AT = "2026-11-27T01:00:00.000Z"


def rec(map_=None, confirmed=True, verdict=None, **extra):
    out = {"map": dict(map_ or {"A": "1"}), "ms": 100, "confirmed": confirmed}
    out["verdict"] = verdict or ("right" if confirmed else None)
    if out["verdict"] is None:
        del out["verdict"]
    out.update(extra)
    return out


def valid(changes, ids=None):
    good, bad = state.check_changes(changes, ids)
    assert bad == {}, bad
    return good


def apply(snapshot, changes, by="me"):
    return state.apply_changes(snapshot, valid(changes), by=by, at=AT, client="c")


def item(base, record, ms=0):
    return {"base": base, "record": record, "msAdd": ms}


# ---------------------------------------------------------------- the merge rules (pure)

def test_content_ignores_time_versions_and_names():
    a = rec(ms=5, v=3, by="x", at="t", changed=True)
    b = rec(ms=999)
    assert state.content_of(a) == state.content_of(b) == {"state": "confirmed", "map": {"A": "1"}}
    assert state.content_of(rec(confirmed=False, verdict="wrong")) == {"state": "wrong", "map": {"A": "1"}}
    assert state.content_of(rec(confirmed=False)) is None and state.content_of(None) is None
    assert state.content_of(rec(confirmed=False, verdict="right")) is None        # confirmed, then edited
    assert state.version_of(None) == 0 and state.version_of(rec()) == 0 and state.version_of(rec(v=4)) == 4


def test_different_questions_from_two_people_both_land():
    first, results, _, changed = apply(snap({}), {"Q0001": item(0, rec())}, by="wang")
    second, results2, _, _ = apply(first, {"Q0002": item(0, rec({"A": "2"}))}, by="li")
    answers = second["state"]["answers"]
    assert changed and results["Q0001"]["status"] == results2["Q0002"]["status"] == "saved"
    assert answers["Q0001"]["by"] == "wang" and answers["Q0002"]["by"] == "li"
    assert answers["Q0001"]["v"] == answers["Q0002"]["v"] == 1 and answers["Q0001"]["at"] == AT


def test_same_question_stale_base_different_answer_is_a_conflict_and_changes_nothing():
    current = snap({"Q0001": rec(v=1, by="wang", at="t1")})
    out, results, log, changed = apply(current, {"Q0001": item(0, rec({"A": "2"}), ms=500)}, by="li")
    assert results["Q0001"]["status"] == "conflict" and results["Q0001"]["record"]["by"] == "wang"
    assert out == current and not changed                                          # not even the time
    assert log[0]["result"] == "conflict" and log[0]["mine"]["map"] == {"A": "2"} and log[0]["theirs"]["map"] == {"A": "1"}


def test_same_question_same_answer_is_not_a_conflict_and_stays_with_the_first():
    current = snap({"Q0001": rec(v=1, by="wang", at="t1", ms=100)})
    out, results, _, changed = apply(current, {"Q0001": item(0, rec(), ms=50)}, by="li")
    assert results["Q0001"]["status"] == "same" and results["Q0001"]["record"]["by"] == "wang"
    assert out["state"]["answers"]["Q0001"]["ms"] == 150 and out["state"]["answers"]["Q0001"]["v"] == 1 and changed


def test_up_to_date_base_replaces_and_counts_up():
    current = snap({"Q0001": rec(v=4, by="wang", ms=100)})
    out, results, _, _ = apply(current, {"Q0001": item(4, rec({"A": "2"}, changed=True), ms=10)}, by="li")
    stored = out["state"]["answers"]["Q0001"]
    assert results["Q0001"]["status"] == "saved"
    assert stored == {"map": {"A": "2"}, "confirmed": True, "verdict": "right", "changed": True, "ms": 110, "v": 5, "by": "li", "at": AT}


def test_old_records_without_a_version_are_version_zero():
    current = snap({"Q0001": rec()})                                               # written before 2026-11-27
    assert apply(current, {"Q0001": item(0, rec({"A": "2"}))})[1]["Q0001"]["status"] == "saved"
    assert apply(current, {"Q0001": item(1, rec({"A": "2"}))})[1]["Q0001"]["status"] == "conflict"


def test_stale_base_over_a_question_without_an_answer_is_saved():
    current = snap({"Q0001": {"map": {"A": "2"}, "confirmed": False, "v": 3, "by": "wang", "at": "t"}})   # wang un-confirmed it
    out, results, _, _ = apply(current, {"Q0001": item(1, rec())}, by="li")
    assert results["Q0001"]["status"] == "saved" and out["state"]["answers"]["Q0001"]["v"] == 4


def test_un_confirming_keeps_the_version_and_counts_as_not_seen():
    current = snap({"Q0001": rec(v=2)})
    out, results, _, _ = apply(current, {"Q0001": item(2, None)}, by="li")
    stored = out["state"]["answers"]["Q0001"]
    assert results["Q0001"]["status"] == "saved" and stored["v"] == 3 and stored["confirmed"] is False and "verdict" not in stored
    assert state.summary(out)["confirmed"] == 0 and state.status_of(stored) == "todo"
    again, results, _, _ = apply(out, {"Q0001": item(2, rec({"A": "2"}))}, by="zhang")   # a page that saw version 2: no answer to lose
    assert results["Q0001"]["status"] == "saved" and again["state"]["answers"]["Q0001"]["v"] == 4
    late, results, _, _ = apply(again, {"Q0001": item(2, None)}, by="li")                 # undoing zhang's newer answer: conflict
    assert results["Q0001"]["status"] == "conflict"


def test_versions_never_repeat_so_an_old_base_cannot_match_a_new_answer():
    """A, B and C: A confirms (1), A un-confirms (2), C confirms (3). B saw version 1: B's change is a conflict."""
    s1 = apply(snap({}), {"Q0001": item(0, rec())}, by="A")[0]
    s2 = apply(s1, {"Q0001": item(1, None)}, by="A")[0]
    s3 = apply(s2, {"Q0001": item(2, rec({"A": "2"}))}, by="C")[0]
    assert apply(s3, {"Q0001": item(1, rec({"A": "gone"}))}, by="B")[1]["Q0001"]["status"] == "conflict"


def test_time_only_items_add_time_without_a_version():
    current = snap({"Q0001": rec(v=1, ms=100)})
    out, results, _, changed = state.apply_changes(current, valid({"Q0001": {"msAdd": 40}, "Q0002": {"msAdd": 7}}), by="x", at=AT)
    assert out["state"]["answers"]["Q0001"]["ms"] == 140 and out["state"]["answers"]["Q0001"]["v"] == 1
    assert "Q0002" not in out["state"]["answers"] and results["Q0002"] == {"status": "same", "record": None} and changed


def test_check_changes_refuses_bad_items_one_by_one_and_cuts_time_and_names_are_checked():
    good = {"Q0001": item(0, rec())}
    assert valid(good, {"Q0001"})["Q0001"]["base"] == 0
    for bad in ({}, [], None, "x"):
        with pytest.raises(state.StateError):
            state.check_changes(bad)                                                # not a set of changes at all: 400
    items = {"Q0001": 3, "Q0002": {"base": -1, "record": None}, "Q0003": {"base": True, "record": None},
             "Q0004": {"base": 0, "record": {"map": {"A": 1}}}, "Q0005": {"base": 0, "record": {"map": [], "confirmed": True}},
             "Q0006": {"base": 0, "record": {"map": {}, "confirmed": "yes"}}, "Q0007": {"msAdd": -5}, "Q0008": item(0, rec()),
             "Q0009": {"msAdd": 10 ** 12}, "Q9999": item(0, rec())}
    good, bad = state.check_changes(items, {f"Q{n:04d}" for n in range(1, 10)})
    assert set(good) == {"Q0008", "Q0009"} and set(bad) == {"Q0001", "Q0002", "Q0003", "Q0004", "Q0005", "Q0006", "Q0007", "Q9999"}
    assert good["Q0009"]["msAdd"] == state.MS_ADD_MAX                               # a day at most, never a refusal
    assert "unknown question" in bad["Q9999"]
    assert state.check_name("  小  王 ") == "小 王"
    for bad_name in (None, "", "   ", 5, "x" * 41):
        with pytest.raises(state.StateError):
            state.check_name(bad_name)


def test_legacy_diff_compares_answers_only_and_lists_the_pages_own_changes():
    file_now = snap({"Q0001": rec(v=1, by="wang"), "Q0002": rec()})
    same, _ = state.legacy_diff(file_now, snap({"Q0001": rec(ms=9), "Q0002": rec()}, index=5), None)
    assert same
    base = snap({"Q0002": rec()})                                                  # the page last saw only Q0002
    same, own = state.legacy_diff(file_now, snap({"Q0002": rec(), "Q0003": rec()}), base)
    assert not same and set(own) == {"Q0003"}                                      # missing Q0001 is staleness, not a change


def test_import_into_versions_the_imported_questions_and_keeps_records_without_answers():
    current = snap({"Q0001": rec(v=2, by="wang"), "Q0002": {"map": {}, "confirmed": False, "v": 5, "by": "li", "at": "t"}, "Q0003": rec()})
    incoming = snap({"Q0001": rec({"A": "2"}), "Q0002": rec(), "Q0003": rec(), "Q0004": rec(v=9, by="someone")})
    answers = state.import_into(current, incoming, now=AT)["state"]["answers"]
    assert answers["Q0001"]["v"] == 3 and answers["Q0001"]["via"] == "import" and "by" not in answers["Q0001"]
    assert answers["Q0002"]["v"] == 6 and answers["Q0002"]["confirmed"] is True
    assert answers["Q0003"] == rec()                                               # the same answer: untouched
    assert answers["Q0004"]["v"] == 1 and "by" not in answers["Q0004"]


# ---------------------------------------------------------------- the file: history, log, other tools

def test_save_answers_writes_once_per_save_with_history_log_and_named_since(tmp_path):
    path = tmp_path / "state.json"
    first = state.save_answers(path, KEY, valid({"Q0001": item(0, rec()), "Q0002": item(0, rec())}), by="wang", client="c1")
    assert first["rev"] == 1 and first["written"]
    nothing = state.save_answers(path, KEY, valid({"Q0001": item(1, rec())}), by="li")
    assert nothing["rev"] == 1 and not nothing["written"]                           # the same answer: no write
    conflict = state.save_answers(path, KEY, valid({"Q0001": item(0, rec({"A": "2"}))}), by="li")
    assert conflict["results"]["Q0001"]["status"] == "conflict" and conflict["rev"] == 1
    on_disk = state.read_snapshot(path)
    assert on_disk["namedSince"] == first["savedAt"] and len(list(state.history_dir(path).iterdir())) == 1
    log = [json.loads(line) for line in state.log_path(path).read_text(encoding="utf-8").splitlines()]
    assert [e["result"] for e in log] == ["saved", "saved", "same", "conflict"] and all(e["rev"] == 1 for e in log)
    with pytest.raises(state.StateError):
        state.save_answers(path, KEY + "_blind", valid({"Q0001": item(1, None)}), by="x")


def test_the_version_being_replaced_always_has_a_history_copy(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({**snap({"Q0001": rec()}), "rev": 208}), encoding="utf-8")   # written without history
    state.save_answers(path, KEY, valid({"Q0002": item(0, rec())}), by="li")
    assert state.history_snapshot(path, 208)["state"]["answers"].keys() == {"Q0001"}       # kept before rev 209
    assert state.history_snapshot(path, 209)["rev"] == 209 and state.history_snapshot(path, 5) is None


def test_tools_read_the_new_fields_and_records_without_answers_as_before(tmp_path):
    answers = {
        "Q0001": rec(),                                                                         # before 2026-11-27
        "Q0002": rec({"A": "2"}, v=3, by="wang", at=AT, changed=True),
        "Q0003": rec(confirmed=False, verdict="wrong", v=1, by="li", at=AT),
        "Q0004": {"map": {"A": "2"}, "confirmed": False, "ms": 10, "v": 2, "by": "li", "at": AT},   # un-confirmed
    }
    path = tmp_path / "state.json"
    path.write_text(json.dumps({**snap(answers), "rev": 9, "namedSince": AT}), encoding="utf-8")
    loaded = state.read_snapshot(path)
    assert loaded["namedSince"] == AT and loaded["rev"] == 9
    assert state.summary(loaded) == {"confirmed": 2, "wrong": 1, "changed": 1, "ms_total": 300}
    questions = [{"id": f"Q000{n}", "flags": [], "model": {"map": {"A": "1"}}} for n in range(1, 6)]
    over = state.overview(loaded, questions)
    assert over["counts"] == {"same": 1, "changed": 1, "unclear": 0, "wrong": 1, "todo": 2}
    merged = merge.merge({"meta": META, "questions": questions}, merge.progress_answers(json.loads(path.read_text(encoding="utf-8"))))
    sources = {qid: a["source"] for qid, a in merged["answers"].items()}
    assert sources == {"Q0001": "human", "Q0002": "human", "Q0003": "human_marked_wrong_not_fixed", "Q0004": "model_first_pass", "Q0005": "model_first_pass"}
    assert merged["answers"]["Q0004"]["map"] == {"A": "1"}                                      # the half edit is not an answer
    counted, ignored = blind.confirmed_answers(json.loads(path.read_text(encoding="utf-8")))
    assert set(counted) == {"Q0001", "Q0002"} and ignored == 2


# ---------------------------------------------------------------- over HTTP

def test_get_an_earlier_version_of_the_file(running):
    post(running, {"Q0001": {"base": 0, "record": rec()}})
    post(running, {"Q0002": {"base": 0, "record": rec()}})
    status, body = get_state(running)
    assert body["rev"] == 2
    status, _, data = call(running, "GET", "/api/state?rev=1")
    assert status == 200 and json.loads(data)["rev"] == 1 and set(json.loads(data)["state"]["answers"]) == {"Q0001"}
    assert call(running, "GET", "/api/state?rev=2")[0] == 200
    assert call(running, "GET", "/api/state?rev=7")[0] == 404
    assert call(running, "GET", "/api/state?mode=blind&rev=1")[0] == 404           # the blind file has no versions yet


def test_post_refuses_bad_requests_and_writes_nothing(running):
    good = {"Q0001": {"base": 0, "record": rec()}}
    assert post(running, good, by="")[0] == 400                                     # a name is required
    assert post(running, good, key=KEY + "_blind")[0] == 400
    status, body = post(running, {"Q9999": {"base": 0, "record": rec()}, "Q0001": {"base": "x", "record": rec()}})
    assert status == 200 and {q: r["status"] for q, r in body["results"].items()} == {"Q9999": "invalid", "Q0001": "invalid"}
    assert body["rev"] == 0                                                          # bad items are refused one by one
    assert post(running, good, client="x" * 65)[0] == 400
    assert call(running, "POST", "/api/answers", b"[1]")[0] == 400
    assert post(running, [])[0] == 400
    status, _, _ = call(running, "POST", "/api/answers", b'{"key": "%s", "by": "x", "changes": {"Q0001": {"msAdd": Infinity}}}' % KEY.encode())
    assert status == 200                                                             # refused as one bad item, the server keeps going
    assert call(running, "POST", "/api/answers", b"{}", headers={"Content-Type": "text/plain"})[0] == 415
    status, _, _ = call(running, "POST", "/api/answers", {"key": KEY, "by": "x", "changes": good}, headers={"Origin": "http://evil.example"})
    assert status == 403
    assert call(running, "POST", "/api/other", b"{}")[0] == 404
    assert call(running, "POST", "/api/state", b"{}")[0] == 405
    assert not running.state_path.exists()


def test_one_bad_item_does_not_block_the_others(running):
    status, body = post(running, {"Q0001": {"base": 0, "record": rec(), "msAdd": 10 ** 9}, "Q9999": {"base": 0, "record": rec()}})
    assert status == 200 and body["results"]["Q0001"]["status"] == "saved" and body["results"]["Q9999"]["status"] == "invalid"
    assert body["results"]["Q0001"]["record"]["ms"] == state.MS_ADD_MAX
    log = [json.loads(line) for line in state.log_path(running.state_path).read_text(encoding="utf-8").splitlines()]
    assert [e["result"] for e in log] == ["saved", "invalid"]


def test_presence_claims_are_exclusive_explicit_opens_are_not_and_pages_expire(running):
    def beat(client, qid, claim=False, by="x", leaving=False):
        status, _, data = call(running, "POST", "/api/presence", {"client": client, "by": by, "qid": qid, "claim": claim, "leaving": leaving})
        assert status == 200
        return json.loads(data)

    assert beat("a", "Q0005", claim=True, by="wang")["ok"] is True
    refused = beat("b", "Q0005", claim=True, by="li")
    assert refused["ok"] is False and refused["holder"]["by"] == "wang" and refused["rev"] == 0
    opened = beat("b", "Q0005", claim=False, by="li")                               # a person opened it on purpose
    assert opened["ok"] is True and [o["by"] for o in opened["others"]] == ["wang"]
    assert sorted((p["by"], p["qid"]) for p in opened["people"]) == [("li", "Q0005"), ("wang", "Q0005")]
    assert beat("a", "Q0005", claim=True)["ok"] is True                              # staying on one's own question is fine
    beat("a", None, leaving=True)
    assert [p["by"] for p in json.loads(call(running, "GET", "/api/presence")[2])["people"]] == ["li"]
    assert json.loads(call(running, "GET", "/api/presence?mode=blind")[2])["people"] == []   # modes are separate
    assert call(running, "POST", "/api/presence", {"client": "c", "qid": "Q9999"})[0] == 400
    assert call(running, "POST", "/api/presence", {"qid": "Q0001"})[0] == 400       # a client id is required

    clock = [100.0]
    table = gold_server.Presence(ttl=15, clock=lambda: clock[0])
    table.beat("main", "a", "wang", "Q0001", claim=True)
    clock[0] += 16                                                                   # no heartbeat for 16 s
    assert table.beat("main", "b", "li", "Q0001", claim=True)["ok"] is True and [p["by"] for p in table.people("main")] == ["li"]


def test_claims_under_concurrency_give_each_question_to_one_page(running):
    winners = {}
    lock = threading.Lock()

    def page_client(i):
        for n in range(1, 21):
            qid = f"Q{n:04d}"
            status, _, data = call(running, "POST", "/api/presence", {"client": f"c{i}", "by": f"p{i}", "qid": qid, "claim": True})
            if json.loads(data)["ok"]:
                with lock:
                    winners.setdefault(qid, []).append(i)
                return

    threads = [threading.Thread(target=page_client, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(len(v) for v in winners.values()) == [1] * 6                      # six pages, six different questions


def test_many_clients_saving_hundreds_of_times_lose_nothing(running):
    """Four pages, each confirming its own 99 questions one by one, plus a shared question (Q0400) they keep saving
    with stale versions: every own question ends up in the file with its author, versions count every save."""
    errors = []

    def page_client(i):
        base_shared = 0
        rng = random.Random(i)
        for n in range(99):
            qid = f"Q{i * 100 + n + 1:04d}"
            changes = {qid: {"base": 0, "record": rec({"A": str(n % 3)}), "msAdd": 10}}
            if rng.random() < 0.3:
                changes["Q0400"] = {"base": base_shared, "record": rec({"A": f"p{i}"})}
            status, body = post(running, changes, by=f"p{i}", client=f"c{i}")
            if status != 200 or body["results"][qid]["status"] != "saved":
                errors.append((qid, status, body))
            if "Q0400" in changes:
                base_shared = body["results"]["Q0400"]["record"]["v"]               # the page then sees the newest version

    threads = [threading.Thread(target=page_client, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    final = state.read_snapshot(running.state_path)
    answers = final["state"]["answers"]
    for i in range(4):
        for n in range(99):
            qid = f"Q{i * 100 + n + 1:04d}"
            assert answers[qid]["by"] == f"p{i}" and answers[qid]["map"] == {"A": str(n % 3)} and answers[qid]["v"] == 1, qid
    assert len(list(state.history_dir(running.state_path).iterdir())) == final["rev"]
    log = [json.loads(line) for line in state.log_path(running.state_path).read_text(encoding="utf-8").splitlines()]
    saved = [e for e in log if e["result"] == "saved"]
    assert len(saved) == 396 + answers["Q0400"]["v"]                                 # every new version is in the log once
    assert {e["result"] for e in log if e["q"] == "Q0400"} <= {"saved", "same", "conflict"}


def test_cli_import_into_a_running_file_bumps_versions(tmp_path, capsys):
    page_dir = tmp_path / "page"
    page_dir.mkdir()
    (page_dir / "data.js").write_text("window.GOLD = " + json.dumps({"meta": META, "questions": [{"id": "Q0001"}, {"id": "Q0002"}]}) + ";\n", encoding="utf-8")
    out = tmp_path / "state.json"
    state.save_answers(out, KEY, valid({"Q0001": item(0, rec())}), by="wang")
    incoming = tmp_path / "in.json"
    incoming.write_text(json.dumps(snap({"Q0001": rec({"A": "2"}), "Q0002": rec()})), encoding="utf-8")
    parser = argparse.ArgumentParser(prog="idgold")
    state.add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["state", "import", str(incoming), "--page", str(page_dir), "--out", str(out), "--into"])
    assert args.func(args) == 0
    answers = state.read_snapshot(out)["state"]["answers"]
    assert answers["Q0001"]["v"] == 2 and answers["Q0001"]["via"] == "import" and answers["Q0002"]["v"] == 1
    incoming.write_text(json.dumps(snap({"Q0002": rec({"A": "2"})})), encoding="utf-8")   # --force replaces, versions still go up
    args = parser.parse_args(["state", "import", str(incoming), "--page", str(page_dir), "--out", str(out), "--force"])
    assert args.func(args) == 0
    answers = state.read_snapshot(out)["state"]["answers"]
    assert answers["Q0002"]["v"] == 2 and set(answers) == {"Q0002"}
