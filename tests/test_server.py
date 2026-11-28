"""`idgold server`: state API (404, per-question POST, GET, old-page PUT, history, key check, blind file) and static files with Range.

The per-question rules and presence are tested in more detail in test_multi.py."""
from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from idgold import server as gold_server
from idgold import state

META = {"session": "sess1", "hour": "2026-01-02_03h", "f0": 0, "f1": 99, "seed": 7}
KEY = "gold_check_sess1_2026-01-02_03h_seed7"
CLIP = bytes(range(256)) * 40          # 10240 bytes, stands in for an mp4


def snap(answers=None, key=KEY, index=0):
    return {"key": key, "savedAt": "2026-01-02T00:00:00.000Z", "state": {"index": index, "filter": "all", "answers": answers or {}}}


def rec(**extra):
    out = {"map": {"A": "1"}, "ms": 100, "confirmed": True, "changed": False, "verdict": "right"}
    if "map" in extra:
        extra["map"] = dict(extra["map"])
    out.update(extra)
    return out


@pytest.fixture()
def page(tmp_path):
    page_dir = tmp_path / "page"
    page_dir.mkdir()
    (page_dir / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (page_dir / "data.js").write_text("window.GOLD = " + json.dumps({"meta": META, "questions": [{"id": f"Q{n:04d}", "clip": "clips/Q0001.mp4"} for n in range(1, 401)]}) + ";\n", encoding="utf-8")
    (page_dir / "frames.js").write_text("window.GOLD_FRAMES = {};\n", encoding="utf-8")
    clips = tmp_path / "elsewhere" / "clips"          # the page's clips/ is a symlink to a directory outside the page
    clips.mkdir(parents=True)
    (clips / "Q0001.mp4").write_bytes(CLIP)
    (page_dir / "clips").symlink_to(clips, target_is_directory=True)
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    return page_dir


@pytest.fixture()
def running(page, tmp_path):
    state_path = tmp_path / "work" / "state.json"
    srv = gold_server.make_server(page, state_path, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    srv.url_port = srv.server_address[1]
    srv.state_path = state_path
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def call(srv, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.url_port, timeout=10)
    try:
        payload = None
        hdrs = dict(headers or {})
        if body is not None:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        response = conn.getresponse()
        data = response.read()
        return response.status, dict(response.getheaders()), data
    finally:
        conn.close()


def put(srv, base_rev, snapshot, mode=None, **kwargs):
    path = "/api/state" + (f"?mode={mode}" if mode else "")
    status, _, data = call(srv, "PUT", path, {"baseRev": base_rev, "snapshot": snapshot}, **kwargs)
    return status, json.loads(data)


def post(srv, changes, by="tester", mode=None, key=KEY, client="c1", **kwargs):
    path = "/api/answers" + (f"?mode={mode}" if mode else "")
    status, _, data = call(srv, "POST", path, {"key": key, "by": by, "client": client, "changes": changes}, **kwargs)
    return status, json.loads(data)


def get_state(srv, mode=None):
    path = "/api/state" + (f"?mode={mode}" if mode else "")
    status, _, data = call(srv, "GET", path)
    return status, json.loads(data)


# ---------------------------------------------------------------- state API

def test_get_404_then_post_then_get(running):
    status, body = get_state(running)
    assert status == 404 and body["server"] == "idgold" and body["rev"] == 0 and body["proto"] == 2   # the page detects the server by this

    status, body = post(running, {"Q0001": {"base": 0, "record": rec(), "msAdd": 100}})
    assert status == 200 and body["ok"] is True and body["rev"] == 1 and body["savedAt"]
    saved = body["results"]["Q0001"]
    assert saved["status"] == "saved" and saved["record"]["v"] == 1 and saved["record"]["by"] == "tester" and saved["record"]["ms"] == 100

    status, body = get_state(running)
    assert status == 200 and body["rev"] == 1 and body["key"] == KEY and body["namedSince"] == saved["record"]["at"]
    assert body["state"]["answers"]["Q0001"]["confirmed"] is True and body["state"]["index"] == 0 and body["state"]["filter"] == "all"
    assert state.read_snapshot(running.state_path)["rev"] == 1                      # it is on disk
    status, _, data = call(running, "GET", "/api/state?since=1")                     # nothing new: a small answer
    assert status == 200 and json.loads(data) == {"rev": 1, "unchanged": True}
    assert get_state(running)[1]["rev"] == 1 and "state" in json.loads(call(running, "GET", "/api/state?since=0")[2])


def test_old_page_put_that_changes_something_is_refused_and_nothing_is_written(running):
    assert post(running, {"Q0001": {"base": 0, "record": rec()}})[0] == 200
    before = running.state_path.read_bytes()
    for base_rev, answers in ((1, {"Q0001": rec(), "Q0002": rec()}),              # up to date, adds one
                              (1, {}),                                            # up to date, un-confirms one
                              (0, {"Q0001": rec(verdict="wrong", confirmed=False)}),  # stale
                              (5, {"Q0001": rec()} | {"Q0003": rec()})):          # from the future
        status, body = put(running, base_rev, snap(answers, index=3))
        assert status == 409 and body["reason"] == "old-page" and body["rev"] == 1 and body["baseRev"] == base_rev
    assert running.state_path.read_bytes() == before                                # nothing written
    log = [json.loads(line) for line in state.log_path(running.state_path).read_text(encoding="utf-8").splitlines()]
    refused = [e for e in log if e["result"] == "old-page-refused"]
    assert len(refused) == 4 and set(refused[0]["changes"]) == {"Q0002"} and refused[1]["changes"]["Q0001"]["mine"] is None


def test_old_page_put_that_changes_nothing_is_answered_without_writing(running):
    assert post(running, {"Q0001": {"base": 0, "record": rec()}})[0] == 200
    before = running.state_path.read_bytes()
    status, body = put(running, 1, snap({"Q0001": rec(ms=99999)}, index=7))          # other time and position: not a change
    assert status == 200 and body["rev"] == 1 and body["unchanged"] is True
    status, body = put(running, 0, snap({"Q0001": rec()}))                           # a stale page that says the same: fine too
    assert status == 200 and body["rev"] == 1
    assert running.state_path.read_bytes() == before


def test_every_save_leaves_a_history_copy(running):
    post(running, {"Q0001": {"base": 0, "record": rec()}})
    post(running, {"Q0002": {"base": 0, "record": rec()}})
    post(running, {"Q0002": {"base": 1, "record": rec()}})                            # says the same: no new version, no copy
    history = sorted(state.history_dir(running.state_path).iterdir())
    assert len(history) == 2
    assert [json.loads(p.read_text(encoding="utf-8"))["rev"] for p in history] == [1, 2]
    assert all(p.name.endswith(f"-{i}.json") for i, p in enumerate(history, start=1))


def test_key_mismatch_is_rejected(running):
    for bad in ("gold_check_other_2026-01-02_03h_seed7", KEY + "_blind", KEY.replace("seed7", "seed8")):
        status, body = put(running, 0, snap(key=bad))
        assert status == 400 and "key" in body["error"]
    assert not running.state_path.exists()


def test_bad_requests(running):
    assert call(running, "PUT", "/api/state", b"not json")[0] == 400
    assert call(running, "PUT", "/api/state", {"baseRev": "x", "snapshot": snap()})[0] == 400
    assert call(running, "PUT", "/api/state", {"baseRev": 0})[0] == 400
    assert call(running, "PUT", "/api/state", {"baseRev": 0, "snapshot": {"key": KEY}})[0] == 400
    assert call(running, "PUT", "/api/state", b"{}", headers={"Content-Type": "text/plain"})[0] == 415
    assert call(running, "PUT", "/api/state?mode=other", {"baseRev": 0, "snapshot": snap()})[0] == 400
    assert call(running, "POST", "/api/state", b"{}")[0] == 405
    assert call(running, "PUT", "/index.html", {"baseRev": 0, "snapshot": snap()})[0] == 404
    assert not running.state_path.exists()


def test_cross_origin_writes_and_foreign_host_names_are_refused(running):
    status, _, _ = call(running, "PUT", "/api/state", {"baseRev": 0, "snapshot": snap()}, headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _, _ = call(running, "GET", "/api/state", headers={"Host": "evil.example"})   # DNS rebinding
    assert status == 403
    status, _, _ = call(running, "PUT", "/api/state", {"baseRev": 0, "snapshot": snap()}, headers={"Origin": f"http://127.0.0.1:{running.url_port}"})
    assert status == 200


def test_records_neither_confirmed_nor_wrong_only_keep_a_version(running):
    status, body = post(running, {"Q0001": {"base": 0, "record": {"map": {"A": "2"}, "confirmed": False}}})
    assert status == 200 and body["results"]["Q0001"]["status"] == "same" and body["rev"] == 0   # nothing to keep
    assert not running.state_path.exists()
    post(running, {"Q0001": {"base": 0, "record": rec()}})
    status, body = post(running, {"Q0001": {"base": 1, "record": {"map": {"A": "2"}, "confirmed": False}}})   # edited, not confirmed again
    kept = body["results"]["Q0001"]["record"]
    assert kept["v"] == 2 and kept["confirmed"] is False and "verdict" not in kept and kept["map"] == {"A": "2"}
    assert state.summary(state.read_snapshot(running.state_path))["confirmed"] == 0


def test_blind_progress_is_a_separate_file(running):
    assert get_state(running, "blind")[0] == 404
    assert post(running, {"Q0001": {"base": 0, "record": rec()}}, mode="blind", key=KEY + "_blind")[0] == 200
    assert post(running, {"Q0001": {"base": 0, "record": rec()}}, mode="blind")[0] == 400    # main key on the blind file
    blind_file = running.state_path.with_name("state.blind.json")
    assert blind_file.exists() and not running.state_path.exists()
    assert get_state(running)[0] == 404                                              # the main progress is untouched
    assert get_state(running, "blind")[1]["key"] == KEY + "_blind"
    assert get_state(running, "blind")[1]["state"]["answers"]["Q0001"]["by"] == "tester"
    assert post(running, {"Q0001": {"base": 0, "record": rec()}})[0] == 200           # both can coexist, each with its own rev
    assert get_state(running)[1]["rev"] == 1 and get_state(running, "blind")[1]["rev"] == 1
    assert sorted(p.name for p in running.state_path.parent.iterdir()) == ["state.blind.json", "state.blind.json.history", "state.blind.json.log.jsonl", "state.json", "state.json.history", "state.json.log.jsonl"]


def test_server_refuses_to_start_on_a_state_file_of_another_page(page, tmp_path):
    other = tmp_path / "state.json"
    other.write_text(json.dumps({**snap(key="gold_check_other_x_seed1"), "rev": 2}), encoding="utf-8")
    with pytest.raises(state.StateError):
        gold_server.make_server(page, other, "127.0.0.1", 0)


def test_an_old_browser_snapshot_can_be_used_as_the_state_file(page, tmp_path):
    path = tmp_path / "check_state.json"
    path.write_text(json.dumps(snap({"Q0001": rec()})), encoding="utf-8")            # no rev: written by the old page
    srv = gold_server.make_server(page, path, "127.0.0.1", 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    srv.url_port = srv.server_address[1]
    try:
        status, body = get_state(srv)
        assert status == 200 and body["rev"] == 0
        assert post(srv, {"Q0001": {"base": 0, "record": rec(map={"A": "2"})}})[1]["rev"] == 1   # a record without v is version 0
        assert any(p.name.endswith("-legacy.json") for p in state.history_dir(path).iterdir())   # the old content is kept
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- static files

def test_static_files_and_mime_types(running):
    status, headers, body = call(running, "GET", "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html") and b"<title>t</title>" in body
    assert call(running, "GET", "/index.html")[0] == 200
    status, headers, _ = call(running, "GET", "/data.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert call(running, "GET", "/frames.js")[2] == b"window.GOLD_FRAMES = {};\n"
    status, headers, body = call(running, "GET", "/clips/Q0001.mp4")                # through the symlinked directory
    assert status == 200 and headers["Content-Type"] == "video/mp4" and headers["Accept-Ranges"] == "bytes" and body == CLIP
    status, headers, _ = call(running, "HEAD", "/clips/Q0001.mp4")
    assert status == 200 and headers["Content-Length"] == str(len(CLIP))
    assert call(running, "GET", "/nothing.js")[0] == 404
    assert call(running, "GET", "/clips/")[0] == 404                                  # no directory listings


def test_range_requests_return_206(running):
    status, headers, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": "bytes=100-199"})
    assert status == 206 and body == CLIP[100:200]
    assert headers["Content-Range"] == f"bytes 100-199/{len(CLIP)}" and headers["Content-Length"] == "100"

    status, headers, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": "bytes=10000-"})
    assert status == 206 and body == CLIP[10000:] and headers["Content-Range"] == f"bytes 10000-{len(CLIP) - 1}/{len(CLIP)}"

    status, headers, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": "bytes=-50"})
    assert status == 206 and body == CLIP[-50:]

    status, headers, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": f"bytes=0-{len(CLIP) * 2}"})   # clipped to the end
    assert status == 206 and body == CLIP

    status, headers, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": f"bytes={len(CLIP)}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{len(CLIP)}"

    status, _, body = call(running, "GET", "/clips/Q0001.mp4", headers={"Range": "bytes=0-1,5-6"})                      # multi-range: ignored, whole file
    assert status == 200 and body == CLIP


def test_conditional_requests_use_the_etag(running):
    _, headers, _ = call(running, "GET", "/data.js")
    status, _, body = call(running, "GET", "/data.js", headers={"If-None-Match": headers["ETag"]})
    assert status == 304 and body == b""


def test_paths_cannot_leave_the_page_directory(running):
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/clips/../../secret.txt", "/..%2fsecret.txt", "//..//secret.txt", "/.hidden"):
        status, _, body = call(running, "GET", path)
        assert status in (403, 404) and b"outside" not in body, path


def test_connection_survives_a_refused_put_with_a_body(running):
    conn = http.client.HTTPConnection("127.0.0.1", running.url_port, timeout=10)
    try:
        conn.request("PUT", "/api/state", body=b"x" * 5000, headers={"Content-Type": "text/plain"})
        first = conn.getresponse()
        first.read()
        assert first.status == 415
        conn.request("GET", "/api/state")                                             # the unread body must not corrupt the next request
        second = conn.getresponse()
        second.read()
        assert second.status == 404
    finally:
        conn.close()


def test_concurrent_writers_on_one_question_never_both_win(running):
    results = []

    def writer(i):
        status, body = post(running, {"Q0001": {"base": 0, "record": rec(map={"A": str(i)})}}, by=f"p{i}", client=f"c{i}")
        results.append(body["results"]["Q0001"]["status"])

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["conflict"] * 7 + ["saved"]
    assert get_state(running)[1]["rev"] == 1


def test_cli_parser_and_start_message(running):
    import argparse

    parser = argparse.ArgumentParser(prog="idgold")
    gold_server.add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["server", "--page", "p", "--state", "s.json"])
    assert args.host == "127.0.0.1" and args.port == 8768 and args.func is gold_server.run
    message = gold_server.describe(running)
    assert f"ssh -L {running.url_port}:127.0.0.1:{running.url_port} <user>@<this-host>" in message and "?mode=blind" in message
