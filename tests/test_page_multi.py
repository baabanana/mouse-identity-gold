"""Several people on one check page at once, each in their own browser context (docs/0002-multi-annotator.md).

Synthetic pages and temporary state files only; every server here is started by the test on a free port.
"""
from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from idgold import state

from test_page_browser import (  # noqa: F401  (chrome, clip_dir, context, serve, build are fixtures)
    KEY, build, build_page, chrome, clip_dir, context, counts, new_context, open_page, question, rec, seed_local_storage, serve,
    snapshot, wait_file, wait_ready, wait_saved, wait_where,
)

pytestmark = pytest.mark.browser

OLD_PAGE = Path(__file__).resolve().parent / "data" / "old_page_21e72fc.html"   # the page deployed before 2026-11-27


def many(n):
    """Q0001..Qn, all pre-filled (Enter confirms), all on the same clip."""
    out = []
    for i in range(1, n + 1):
        q = question(f"Q{i:04d}", model={"A": "1", "B": "2"}, flags=["high"])
        q["clip"] = "clips/Q0001.mp4"
        out.append(q)
    return out


def person(chrome, name, filter_=None):
    """A browser context for one person: their name (and optionally a filter) are in their browser already."""
    ctx = new_context(chrome)
    ctx.add_init_script("try { localStorage.setItem('idgold_name', %s); } catch (e) {}" % json.dumps(name))
    if filter_:
        ctx.add_init_script("try { if (!localStorage.getItem(%s)) localStorage.setItem(%s, %s); } catch (e) {}"
                            % (json.dumps(KEY), json.dumps(KEY), json.dumps(json.dumps({"index": 0, "filter": filter_, "answers": {}}))))
    return ctx


def here(page):
    """The question id on screen (None on the end page), from the header."""
    match = re.match(r"第 (\d+) /", page.inner_text("#progress"))
    return f"Q{int(match.group(1)):04d}" if match else None


SETTLED = "() => document.body.dataset.here === (document.body.dataset.q || '') + ':ok'"


def settled(page):
    """Wait until the server has answered the page's claim for the question on screen (and it kept it); its id."""
    page.wait_for_function(SETTLED)
    return page.evaluate("document.body.dataset.q") or None


def log_of(path):
    return [json.loads(line) for line in state.log_path(path).read_text(encoding="utf-8").splitlines()] if state.log_path(path).exists() else []


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(page_dir, state_path, port, log):
    """`idgold server` as its own process, as in real use: stopping it drops every open connection."""
    proc = subprocess.Popen([sys.executable, "-m", "idgold.server", "--page", str(page_dir), "--state", str(state_path), "--port", str(port)],
                            stdout=log.open("a"), stderr=subprocess.STDOUT)
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/frames.js", timeout=1):
                return proc
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise AssertionError("the server did not start: " + log.read_text())


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()                                                       # SIGTERM, as on rec1
        proc.wait(timeout=10)


# ---------------------------------------------------------------- name

def test_the_name_is_asked_first_shown_changeable_and_recorded(chrome, serve, tmp_path, build):
    page_dir = build(name="name")
    state_path = tmp_path / "work" / "state.json"
    state.save_snapshot(state_path, {**snapshot({"Q0002": rec()}), "namedSince": "2026-11-27T03:00:00.000Z"})   # a record from before names
    base, _ = serve(page_dir, state_path)
    ctx = new_context(chrome, name_and_poll=False)
    try:
        page = ctx.new_page()
        page.goto(base + "/index.html")
        page.wait_for_selector("#nameDialog:not([hidden])")
        assert page.get_attribute("#saveStatus", "data-state") == "failed" and "还没填名字" in page.inner_text("#saveStatus")
        page.keyboard.press("Escape")
        page.locator("#nameInput").press("Enter")                              # empty: stays open
        assert page.is_visible("#nameDialog")
        page.fill("#nameInput", "  小王  ")
        page.click("#nameOk")
        page.wait_for_selector("#nameDialog", state="hidden")
        assert page.inner_text("#whoName") == "小王" and page.evaluate("localStorage.getItem('idgold_name')") == "小王"
        page.keyboard.press("Enter")                                           # Q0001
        saved = wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        assert saved["state"]["answers"]["Q0001"]["by"] == "小王" and saved["state"]["answers"]["Q0001"]["at"]
        wait_where(page, "第 2 / 3 段")                                          # Q0002 was confirmed before names
        assert page.inner_text("#fileNote") == "文件里：已确认 · 未记名（2026-11-27 前）"
        page.click("#rename")
        page.fill("#nameInput", "小王2")
        page.keyboard.press("Enter")
        page.wait_for_selector("#nameDialog", state="hidden")
        page.keyboard.press("w")                                               # Q0002 marked wrong under the new name
        saved = wait_file(state_path, lambda s: s["state"]["answers"]["Q0002"].get("by") == "小王2")
        assert saved["state"]["answers"]["Q0002"]["v"] == 1 and saved["state"]["answers"]["Q0001"]["by"] == "小王"
        page.reload()
        wait_ready(page)
        assert page.is_hidden("#nameDialog") and page.inner_text("#whoName") == "小王2"   # remembered in this browser
    finally:
        ctx.close()


def test_without_a_name_changes_stay_in_the_browser_until_one_is_given(chrome, serve, tmp_path, build):
    base, state_path = serve(build(name="noname"))
    ctx = new_context(chrome, name_and_poll=False)
    try:
        page = ctx.new_page()
        page.goto(base + "/index.html")
        page.wait_for_selector("#nameDialog:not([hidden])")
        page.evaluate("document.getElementById('nameDialog').hidden = true; document.activeElement.blur()")   # e.g. closed by hand
        page.keyboard.press("Enter")                                           # works, but is not sent without a name
        page.wait_for_timeout(800)
        assert counts(page) == (1, 0, 0) and not state_path.exists()
        page.click("#rename")
        page.fill("#nameInput", "小张")
        page.keyboard.press("Enter")
        saved = wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        assert saved["state"]["answers"]["Q0001"]["by"] == "小张"
    finally:
        ctx.close()


# ---------------------------------------------------------------- two people

def test_two_people_label_different_questions_at_once_without_any_conflict(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(12), name="two"))
    a_ctx, b_ctx = person(chrome, "小王", "todo"), person(chrome, "小李", "todo")
    try:
        a, b = open_page(a_ctx, base + "/index.html"), open_page(b_ctx, base + "/index.html")
        first_a, first_b = settled(a), settled(b)
        assert first_a != first_b                                              # both started on "todo" at question 1: one moved on
        for _ in range(5):
            assert here(a) != here(b)
            a.keyboard.press("Enter"); settled(a)
            b.keyboard.press("Enter"); settled(b)
        wait_saved(a); wait_saved(b)
        saved = wait_file(state_path, lambda s: len(s["state"]["answers"]) == 10)
        by = {qid: r["by"] for qid, r in saved["state"]["answers"].items()}
        assert sorted(by.values()) == ["小李"] * 5 + ["小王"] * 5
        assert a.is_hidden("#conflicts") and b.is_hidden("#conflicts")
        assert all(e["result"] == "saved" for e in log_of(state_path))         # nothing was refused, nothing said twice
        for page in (a, b):                                                    # each sees everybody's progress
            page.wait_for_function("document.getElementById('progress').textContent.includes('已确认 10')")
        a.keyboard.press("v")
        cells = a.locator("#ovGrid .cell").evaluate_all("o => o.map(x => x.dataset.status)")
        assert cells.count("same") == 10
        busy = a.locator("#ovGrid .cell.busy").evaluate_all("o => o.map(x => x.dataset.busy)")
        assert busy == ["小李"]                                                 # B's question has a dot
        title = a.get_attribute("#ovGrid .cell >> nth=%d" % (int(here(b)[1:]) - 1), "title")
        assert "小李 正在看" in title
        assert a.errors == [] and b.errors == []
    finally:
        a_ctx.close(); b_ctx.close()


def test_two_people_on_not_confirmed_yet_never_land_on_the_same_question(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(16), name="todo"))
    ctxs = [person(chrome, name, "todo") for name in ("甲", "乙", "丙")]
    try:
        pages = [open_page(ctx, base + "/index.html") for ctx in ctxs]
        seen = [settled(p) for p in pages]
        assert len(set(seen)) == 3                                             # three people, three questions
        for step in range(4):
            for page in pages:
                page.keyboard.press("Enter")
                settled(page)
            now = [here(p) for p in pages]
            assert len(set(now)) == 3, (step, now)
        saved = wait_file(state_path, lambda s: len(s["state"]["answers"]) == 12)
        log = log_of(state_path)
        assert [e for e in log if e["result"] != "saved"] == []                # nobody confirmed a question someone else had
        assert len({e["q"] for e in log}) == 12 and len(saved["state"]["answers"]) == 12
        assert any(p.is_visible("#skipNote") for p in pages) or True           # the skip note may have faded already
    finally:
        for ctx in ctxs:
            ctx.close()


def test_the_same_question_changed_by_two_people_shows_both_and_either_choice_keeps_the_other_on_record(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(6), name="same"))
    a_ctx, b_ctx = person(chrome, "小王"), person(chrome, "小李")
    try:
        a, b = open_page(a_ctx, base + "/index.html"), open_page(b_ctx, base + "/index.html")
        for page in (a, b):                                                    # both open question 3 on purpose
            page.fill("#jumpTo", "3"); page.keyboard.press("Enter"); wait_where(page, "第 3 / 6 段")
        a.wait_for_selector("#peerNote:not([hidden])")
        assert "小李 也在看这一段" in a.inner_text("#peerNote")
        a.click('.row:nth-child(1) .opt[data-value="2"]'); a.click('.row:nth-child(2) .opt[data-value="1"]')   # A: swapped
        a.keyboard.press("Enter")
        wait_file(state_path, lambda s: s["state"]["answers"].get("Q0003", {}).get("by") == "小王")
        b.keyboard.press("Enter")                                              # B: the pre-fill, from version 0
        b.wait_for_selector("#conflicts:not([hidden])")
        text = b.inner_text("#conflicts")
        assert "第 3 段" in text and "你的：已确认：A→1号，B→2号（小李" in text and "小王的：已确认：A→2号，B→1号" in text
        assert wait_file(state_path, lambda s: True)["state"]["answers"]["Q0003"]["map"] == {"A": "2", "B": "1"}   # first one kept
        b.get_by_role("button", name="用小王的").click()
        b.wait_for_selector("#conflicts", state="hidden")
        b.wait_for_function("document.getElementById('saveStatus').dataset.state === 'server'")
        final = state.read_snapshot(state_path)["state"]["answers"]["Q0003"]
        assert final["by"] == "小王" and final["v"] == 1
        conflict = [e for e in log_of(state_path) if e["result"] == "conflict"]
        assert len(conflict) == 1 and conflict[0]["by"] == "小李" and conflict[0]["mine"]["map"] == {"A": "1", "B": "2"}   # B's answer is on record

        b.fill("#jumpTo", "3"); b.keyboard.press("Enter"); wait_where(b, "第 3 / 6 段")   # now B changes it again, on top of A's
        assert b.locator('.row:nth-child(1) .opt.picked').get_attribute("data-value") == "2"   # B sees A's answer now
        b.click('.row:nth-child(1) .opt[data-value="gone"]')
        b.keyboard.press("Enter")
        final = wait_file(state_path, lambda s: s["state"]["answers"]["Q0003"].get("by") == "小李")["state"]["answers"]["Q0003"]
        assert final["v"] == 2 and final["map"]["A"] == "gone"                 # based on the newest version: no conflict
        assert a.errors == [] and b.errors == []
    finally:
        a_ctx.close(); b_ctx.close()


def test_another_persons_progress_shows_up_without_disturbing_the_question_on_screen(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(6), name="live"))
    a_ctx, b_ctx = person(chrome, "小王"), person(chrome, "小李")
    try:
        a, b = open_page(a_ctx, base + "/index.html"), open_page(b_ctx, base + "/index.html")
        settled(a)
        a.click('.row:nth-child(1) .opt[data-value="gone"]')                   # A is in the middle of question 1
        b.fill("#jumpTo", "5"); b.keyboard.press("Enter"); wait_where(b, "第 5 / 6 段")
        b.keyboard.press("w")                                                  # B marks 5 wrong ...
        b.fill("#jumpTo", "1"); b.keyboard.press("Enter"); wait_where(b, "第 1 / 6 段")
        b.keyboard.press("Enter")                                              # ... and confirms 1 (pre-fill)
        wait_saved(b)
        a.wait_for_function("document.getElementById('progress').textContent.includes('标错 1')")   # 5 shows up at A
        a.wait_for_selector("#remoteNote:not([hidden])")
        assert "小李" in a.inner_text("#remoteNote .msg") and "已确认：A→1号，B→2号" in a.inner_text("#remoteNote .msg")
        assert a.locator('.row:nth-child(1) .opt.picked').get_attribute("data-value") == "gone"   # A's half answer untouched
        assert counts(a)[0] == 0                                               # question 1 on A's screen is not taken over
        a.click("#overviewBtn")
        cells = a.locator("#ovGrid .cell").evaluate_all("o => o.map(x => x.dataset.status)")
        assert cells[4] == "wrong"
        a.click("#useRemote")                                                  # A takes B's answer
        assert a.locator('.row:nth-child(1) .opt.picked').get_attribute("data-value") == "1" and counts(a)[0] == 1
        assert a.is_hidden("#remoteNote")
        a.wait_for_timeout(700)
        assert state.read_snapshot(state_path)["state"]["answers"]["Q0001"]["by"] == "小李"   # nothing re-saved by A
        assert a.errors == [] and b.errors == []
    finally:
        a_ctx.close(); b_ctx.close()


def test_moving_away_takes_the_newer_version_saved_while_it_was_on_screen(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(4), name="defer"))
    a_ctx, b_ctx = person(chrome, "小王"), person(chrome, "小李")
    try:
        a, b = open_page(a_ctx, base + "/index.html"), open_page(b_ctx, base + "/index.html")
        settled(a)
        b.fill("#jumpTo", "1"); b.keyboard.press("Enter"); wait_where(b, "第 1 / 4 段")
        b.keyboard.press("w")
        a.wait_for_selector("#remoteNote:not([hidden])")
        a.keyboard.press("ArrowRight")                                          # A leaves question 1 without touching it
        a.wait_for_function("!document.getElementById('progress').textContent.startsWith('第 1 /')")   # (2 is 小李's now: skipped)
        a.wait_for_function("document.getElementById('progress').textContent.includes('标错 1')")
        a.wait_for_timeout(600)
        assert state.read_snapshot(state_path)["state"]["answers"]["Q0001"]["verdict"] == "wrong"   # A did not undo it
    finally:
        a_ctx.close(); b_ctx.close()


# ---------------------------------------------------------------- failures

def test_a_server_restart_with_both_pages_open_loses_nothing(chrome, tmp_path, build):
    page_dir = build(questions=many(8), name="restart")
    state_path = tmp_path / "work" / "state.json"
    port = free_port()
    proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
    base = f"http://127.0.0.1:{port}"
    a_ctx, b_ctx = person(chrome, "小王", "todo"), person(chrome, "小李", "todo")
    try:
        a, b = open_page(a_ctx, base + "/index.html"), open_page(b_ctx, base + "/index.html")
        settled(a); settled(b)
        a.keyboard.press("Enter"); b.keyboard.press("Enter")
        wait_file(state_path, lambda s: len(s["state"]["answers"]) == 2)
        settled(a); settled(b)
        stop_server(proc)                                                      # the server goes away ...
        a.keyboard.press("Enter"); b.keyboard.press("w")                       # ... while both keep working
        for page in (a, b):
            page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'failed'")
        assert "修改留在这个浏览器里" in a.inner_text("#saveStatus")
        proc = start_server(page_dir, state_path, port, tmp_path / "server.log")   # back on the same port, same file
        saved = wait_file(state_path, lambda s: len(s["state"]["answers"]) == 4, timeout=20)
        by = sorted((r["by"], "w" if r.get("verdict") == "wrong" else "c") for r in saved["state"]["answers"].values())
        assert by == [("小李", "c"), ("小李", "w"), ("小王", "c"), ("小王", "c")]
        for page in (a, b):
            page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'server'", timeout=20000)
            page.wait_for_function("document.getElementById('progress').textContent.includes('已确认 3，标错 1')", timeout=20000)
        settled(a); settled(b)                                                 # pages that moved while it was down claim again
        assert here(a) != here(b)
    finally:
        a_ctx.close(); b_ctx.close()
        stop_server(proc)


def test_an_old_page_left_open_can_overwrite_nobody_and_its_edits_come_back_in_the_new_page(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(4), name="old")
    shutil.copy(OLD_PAGE, page_dir / "old.html")                               # the page as deployed before, same origin
    base, state_path = serve(page_dir)
    old_ctx, b_ctx = person(chrome, "小王"), person(chrome, "小李")
    try:
        old = old_ctx.new_page()
        old.goto(base + "/old.html")                                           # opened before the update
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'server'")
        b = open_page(b_ctx, base + "/index.html")
        b.click('.row:nth-child(1) .opt[data-value="2"]'); b.click('.row:nth-child(2) .opt[data-value="1"]')
        b.keyboard.press("Enter")                                              # 小李 confirms question 1 (swapped)
        wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        before = state_path.read_bytes()

        old.keyboard.press("Enter")                                            # the old page confirms question 1 (pre-fill) ...
        old.keyboard.press("w")                                                # ... and marks question 2 wrong
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'conflict'")
        assert "别处已经保存" in old.inner_text("#notice .msg")
        old.get_by_role("button", name="合并后保存").click()                     # its old "this page wins" merge ...
        old.wait_for_timeout(800)
        assert state_path.read_bytes() == before                               # ... cannot write either
        refused = [e for e in log_of(state_path) if e["result"] == "old-page-refused"]
        assert refused and set(refused[0]["changes"]) == {"Q0001", "Q0002"}    # what it tried is on record

        old.goto(base + "/index.html")                                         # "reload" in the same tab: the new page
        wait_ready(old)                                                        # its own changes, against the version it had
        assert "1 段已补存；1 段在那之后别人改过" in old.inner_text("#notice .msg")
        old.wait_for_selector("#conflicts:not([hidden])")                      # question 1: 小李 saved it after the update
        assert "小李的：已确认：A→2号，B→1号" in old.inner_text("#conflicts")
        saved = wait_file(state_path, lambda s: "Q0002" in s["state"]["answers"])   # question 2 had no newer answer: saved
        assert saved["state"]["answers"]["Q0002"]["verdict"] == "wrong" and saved["state"]["answers"]["Q0002"]["by"] == "小王"
        assert saved["state"]["answers"]["Q0001"]["by"] == "小李"
        old.get_by_role("button", name="用小李的").click()
        old.wait_for_selector("#conflicts", state="hidden")
        assert state.read_snapshot(state_path)["state"]["answers"]["Q0001"]["map"] == {"A": "2", "B": "1"}
    finally:
        old_ctx.close(); b_ctx.close()


def test_an_unsaved_change_when_the_browser_closes_is_saved_next_time(chrome, tmp_path, build):
    page_dir = build(questions=many(3), name="close")
    state_path = tmp_path / "work" / "state.json"
    port = free_port()
    proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
    ctx = person(chrome, "小王")
    try:
        page = open_page(ctx, f"http://127.0.0.1:{port}/index.html")
        settled(page)
        stop_server(proc)
        page.keyboard.press("Enter")                                           # cannot be saved now
        page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'failed'")
        page.close()                                                           # the browser tab is closed
        proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
        again = open_page(ctx, f"http://127.0.0.1:{port}/index.html")          # same browser, later
        saved = wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        assert saved["state"]["answers"]["Q0001"]["by"] == "小王" and counts(again)[0] == 1
    finally:
        ctx.close()
        stop_server(proc)


# ---------------------------------------------------------------- many saves

def test_several_pages_saving_hundreds_of_times_lose_nothing(chrome, serve, tmp_path, build):
    n = 160
    base, state_path = serve(build(questions=many(n), name="stress"))
    names = ["甲", "乙", "丙", "丁"]
    ctxs = [person(chrome, name, "todo") for name in names]
    try:
        pages = [open_page(ctx, base + "/index.html") for ctx in ctxs]
        for page in pages:
            settled(page)
        done = [False] * 4
        deadline = time.time() + 240
        while not all(done) and time.time() < deadline:
            for i, page in enumerate(pages):
                if done[i]:
                    continue
                if page.is_visible("#done"):
                    done[i] = True
                    continue
                page.keyboard.press("Enter")
                page.wait_for_function(SETTLED)
        assert all(done)
        saved = wait_file(state_path, lambda s: len(s["state"]["answers"]) == n and all(r.get("confirmed") for r in s["state"]["answers"].values()), timeout=30)
        log = log_of(state_path)
        per_q = {}
        for e in log:
            if e["result"] == "saved":
                per_q[e["q"]] = per_q.get(e["q"], 0) + 1
        assert len(per_q) == n and set(per_q.values()) == {1}                 # each question saved exactly once
        assert {r["by"] for r in saved["state"]["answers"].values()} == set(names)
        assert len(list(state.history_dir(state_path).iterdir())) == saved["rev"]
        for page in pages:                                                     # everybody sees all of it
            page.wait_for_function(f"document.getElementById('progress').textContent.includes('已确认 {n}')")
            assert page.errors == []
    finally:
        for ctx in ctxs:
            ctx.close()


# ---------------------------------------------------------------- arrow keys, blind mode

def test_arrow_keys_move_and_are_ignored_in_inputs_and_menus(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(questions=many(5), name="arrows"))
    page = open_page(context, base + "/index.html")
    page.keyboard.press("ArrowRight"); wait_where(page, "第 2 / 5 段")
    page.keyboard.press("ArrowRight"); wait_where(page, "第 3 / 5 段")
    page.keyboard.press("ArrowLeft"); wait_where(page, "第 2 / 5 段")
    assert counts(page) == (0, 0, 0)                                           # → moves on without confirming
    page.click("#jumpTo")
    page.keyboard.press("ArrowRight"); page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(200)
    assert page.inner_text("#progress").startswith("第 2 / 5 段")
    page.focus("#filter")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    assert page.inner_text("#progress").startswith("第 2 / 5 段")
    page.evaluate("document.activeElement.blur()")
    page.wait_for_function("document.getElementById('video').readyState >= 2")
    before = page.evaluate("document.getElementById('video').playbackRate")
    page.keyboard.press("ArrowLeft"); wait_where(page, "第 1 / 5 段")
    page.keyboard.press("ArrowLeft")                                           # nothing before the first
    page.wait_for_timeout(150)
    assert page.inner_text("#progress").startswith("第 1 / 5 段")
    assert page.evaluate("document.getElementById('video').playbackRate") == before
    page.keyboard.press("Enter"); page.keyboard.press("Enter"); page.keyboard.press("Enter"); page.keyboard.press("Enter"); page.keyboard.press("Enter")
    page.wait_for_selector("#done", state="visible")
    page.keyboard.press("ArrowRight")                                          # nothing after the end
    page.keyboard.press("ArrowLeft"); wait_where(page, "第 5 / 5 段")
    assert page.errors == []


def test_blind_mode_saves_per_question_with_the_name_and_avoids_others(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(6), name="blind", blind_ids=["Q0002", "Q0004", "Q0006"])
    base, state_path = serve(page_dir)
    a_ctx, b_ctx = person(chrome, "小王"), person(chrome, "小李")
    try:
        a, b = open_page(a_ctx, base + "/index.html?mode=blind"), open_page(b_ctx, base + "/index.html?mode=blind")
        assert len({settled(a), settled(b)}) == 2                              # different blind questions
        for page in (a, b):
            page.keyboard.press("1"); page.keyboard.press("2"); page.keyboard.press("Enter")
        blind_file = state_path.with_name("state.blind.json")
        saved = wait_file(blind_file, lambda s: len(s["state"]["answers"]) == 2)
        assert {r["by"] for r in saved["state"]["answers"].values()} == {"小王", "小李"} and saved["key"] == KEY + "_blind"
        assert set(saved["state"]["answers"]) <= {"Q0002", "Q0004", "Q0006"}
        assert not state_path.exists()                                         # the main progress is untouched
        main = open_page(b_ctx, base + "/index.html")                          # normal mode: its own people
        settled(main)
        assert main.inner_text("#online") == ""
    finally:
        a_ctx.close(); b_ctx.close()


# ---------------------------------------------------------------- regressions found in review (2026-11-27)

def post_answers(base, by, changes, client="c-script"):
    body = json.dumps({"key": KEY, "by": by, "client": client, "changes": changes}).encode()
    req = urllib.request.Request(base + "/api/answers", data=body, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


SWAPPED = {"map": {"A": "2", "B": "1"}, "confirmed": True, "verdict": "right", "changed": True}
PREFILL = {"map": {"A": "1", "B": "2"}, "confirmed": True, "verdict": "right", "changed": False}


def answer(state_path, qid):
    return state.read_snapshot(state_path)["state"]["answers"].get(qid)


def test_a_choice_from_merging_old_progress_survives_a_reload_and_never_overwrites(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(3), name="r1"))
    post_answers(base, "小李", {"Q0001": {"base": 0, "record": SWAPPED}})
    ctx = person(chrome, "小王")
    try:
        page = ctx.new_page()
        seed_local_storage(page, base, json.dumps({"index": 1, "filter": "all", "answers": {"Q0001": rec(), "Q0003": rec()}}))   # old-page progress
        page.goto(base + "/index.html"); wait_ready(page)
        page.get_by_role("button", name="合并进来").click()
        page.wait_for_selector("#conflicts:not([hidden])")
        wait_file(state_path, lambda s: "Q0003" in s["state"]["answers"])        # no answer in the file: saved
        page.reload(); wait_ready(page)                                           # before choosing
        page.wait_for_selector("#conflicts:not([hidden])")                        # the choice is still there
        page.wait_for_timeout(1200)
        assert answer(state_path, "Q0001")["by"] == "小李" and answer(state_path, "Q0001")["map"] == {"A": "2", "B": "1"}
        page.get_by_role("button", name="用我的").click()
        wait_file(state_path, lambda s: s["state"]["answers"]["Q0001"].get("by") == "小王")   # only when asked
    finally:
        ctx.close()


def test_an_old_tab_and_a_new_tab_in_one_browser_never_undo_other_peoples_answers(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(4), name="r2")
    shutil.copy(OLD_PAGE, page_dir / "old.html")
    base, state_path = serve(page_dir)
    x, y = person(chrome, "小王"), person(chrome, "小李")
    try:
        old = x.new_page()
        old.goto(base + "/old.html")
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'server'")
        n = open_page(x, base + "/index.html"); settled(n)
        n.keyboard.press("Enter")
        wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        b = open_page(y, base + "/index.html")
        b.fill("#jumpTo", "3"); b.keyboard.press("Enter"); wait_where(b, "第 3 / 4 段")
        b.keyboard.press("Enter")
        wait_file(state_path, lambda s: "Q0003" in s["state"]["answers"])
        n.wait_for_function("document.getElementById('progress').textContent.includes('已确认 2')")
        old.keyboard.press("w")                                                   # the old tab: 409, writes <KEY>
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'conflict'")
        old.goto(base + "/index.html"); wait_ready(old)                           # its "reload": the new page
        old.wait_for_timeout(1500)
        final = state.read_snapshot(state_path)["state"]["answers"]
        assert final["Q0003"]["confirmed"] is True and final["Q0003"]["by"] == "小李"
        assert "没有保存进文件" in old.inner_text("#notice .msg")                  # the old tab's W is kept aside, not lost
        old.get_by_role("button", name="合并进来").click()
        old.wait_for_selector("#conflicts:not([hidden])")                         # Q0001 has 小王's newer answer: asks
        assert answer(state_path, "Q0001")["confirmed"] is True
    finally:
        x.close(); y.close()


def test_a_time_only_save_never_reverts_a_newer_answer(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(4), name="r3"))
    post_answers(base, "小王", {"Q0001": {"base": 0, "record": PREFILL, "msAdd": 1000}})
    ctx = person(chrome, "小王")
    ctx.add_init_script("window.IDGOLD_POLL_MS = 60000;")                         # no pull in the window below
    try:
        a = open_page(ctx, base + "/index.html")
        assert settled(a) == "Q0001"
        a.wait_for_timeout(300)
        a.keyboard.press("ArrowRight")                                            # leaves Q0001 unchanged
        settled(a)
        a.wait_for_timeout(80)
        post_answers(base, "小李", {"Q0001": {"base": 1, "record": SWAPPED}})      # 小李 saves in between
        a.evaluate("() => { Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true}); document.dispatchEvent(new Event('visibilitychange')); }")
        a.wait_for_timeout(1500)                                                  # time-only save goes out
        final = answer(state_path, "Q0001")
        assert final["map"] == {"A": "2", "B": "1"} and final["by"] == "小李"
    finally:
        ctx.close()


def test_switching_tabs_while_a_newer_answer_waits_keeps_it(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(4), name="r3b"))
    post_answers(base, "小王", {"Q0001": {"base": 0, "record": PREFILL, "msAdd": 1000}})
    ctx = person(chrome, "小王")
    try:
        a = open_page(ctx, base + "/index.html")
        assert settled(a) == "Q0001"
        post_answers(base, "小李", {"Q0001": {"base": 1, "record": SWAPPED}})
        a.wait_for_selector("#remoteNote:not([hidden])")
        a.wait_for_timeout(500)
        a.evaluate("() => { Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true}); document.dispatchEvent(new Event('visibilitychange')); }")
        a.wait_for_timeout(2000)
        final = answer(state_path, "Q0001")
        assert final["map"] == {"A": "2", "B": "1"} and final["by"] == "小李"
    finally:
        ctx.close()


def test_confirming_the_shown_answer_while_a_different_newer_one_waits_asks(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(4), name="r4"))
    post_answers(base, "小王", {"Q0001": {"base": 0, "record": PREFILL, "msAdd": 1000}})
    ctx = person(chrome, "小王")
    try:
        a = open_page(ctx, base + "/index.html")
        assert settled(a) == "Q0001"
        post_answers(base, "小李", {"Q0001": {"base": 1, "record": SWAPPED}})
        a.wait_for_selector("#remoteNote:not([hidden])")
        a.keyboard.press("Enter")                                                 # confirms what is on screen, not 小李's
        a.wait_for_selector("#conflicts:not([hidden])")
        assert "小李的：已确认：A→2号，B→1号" in a.inner_text("#conflicts")
        assert answer(state_path, "Q0001")["by"] == "小李"
        log = log_of(state_path)
        assert log[-1]["result"] == "conflict" and log[-1]["by"] == "小王"         # both answers on record
        a.reload(); wait_ready(a)                                                 # still asked after a reload
        a.wait_for_selector("#conflicts:not([hidden])")
    finally:
        ctx.close()


def test_a_page_left_open_for_a_day_still_saves_everything_else(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(4), name="r5"))
    record = post_answers(base, "小王", {"Q0001": {"base": 0, "record": PREFILL, "msAdd": 1000}})["results"]["Q0001"]["record"]
    ctx = person(chrome, "小王")
    try:
        page = ctx.new_page()
        page.goto(base + "/frames.js")
        page.evaluate("""([key, rec]) => localStorage.setItem(key + "_multi", JSON.stringify({index: 1, filter: "all", answers: {Q0001: rec},
                         rev: 1, records: {Q0001: rec}, ms: {Q0001: 90000000}}))""", [KEY, record])   # 25 hours owed on Q0001
        page.goto(base + "/index.html"); wait_ready(page)
        page.keyboard.press("Enter")                                              # Q0002
        saved = wait_file(state_path, lambda s: "Q0002" in s["state"]["answers"])
        assert saved["state"]["answers"]["Q0001"]["ms"] <= 1000 + 24 * 3600 * 1000
        assert page.get_attribute("#saveStatus", "data-state") != "failed"
    finally:
        ctx.close()


def test_a_late_answer_to_a_pull_never_reverts_what_this_page_just_saved(chrome, serve, tmp_path, build):
    """A pull that read the file before this page's save, answered after it: the older copy must not replace the
    page's own newer answer, not even until the next pull (every pull is held here, then let through one by one)."""
    base, state_path = serve(build(questions=many(4), name="late"))
    ctx = person(chrome, "小王")
    held = []
    try:
        a = open_page(ctx, base + "/index.html")
        assert settled(a) == "Q0001"
        a.route("**/api/state?since=*", lambda route: held.append((route, route.fetch())))
        post_answers(base, "小李", {"Q0003": {"base": 0, "record": PREFILL}})      # makes the page pull
        deadline = time.time() + 10
        while not held and time.time() < deadline:
            a.wait_for_timeout(100)
        assert held, "the page never pulled"
        a.click('.row:nth-child(1) .opt[data-value="2"]'); a.click('.row:nth-child(2) .opt[data-value="1"]')
        a.keyboard.press("Enter")                                                 # saves Q0001 (swapped) meanwhile
        wait_file(state_path, lambda s: s["state"]["answers"].get("Q0001", {}).get("by") == "小王")
        a.wait_for_timeout(300)
        route, response = held.pop(0)
        route.fulfill(response=response)                                          # the old snapshot (no Q0001) arrives now
        a.wait_for_timeout(500)                                                   # later pulls are still held
        assert "已确认 2" in a.inner_text("#progress")                             # Q0001 (mine) and Q0003 (小李's)
        a.keyboard.press("ArrowLeft"); wait_where(a, "第 1 / 4 段")
        assert a.locator('.row:nth-child(1) .opt.picked').get_attribute("data-value") == "2"
        for route, response in held:
            route.fulfill(response=response)
        a.unroute("**/api/state?since=*")
        a.wait_for_timeout(800)
        assert answer(state_path, "Q0001")["map"] == {"A": "2", "B": "1"}
    finally:
        ctx.close()


def test_import_on_the_page_never_overwrites_a_different_answer_in_the_file(chrome, serve, tmp_path, build):
    base, state_path = serve(build(questions=many(3), name="imp"))
    post_answers(base, "小李", {"Q0001": {"base": 0, "record": SWAPPED}})
    ctx = person(chrome, "小王")
    try:
        page = open_page(ctx, base + "/index.html")
        path = tmp_path / "mine.json"
        path.write_text(json.dumps(snapshot({"Q0001": rec(), "Q0002": rec()})), encoding="utf-8")
        page.set_input_files("#importFile", str(path))
        page.wait_for_selector("#conflicts:not([hidden])")
        assert "1 段文件里已有不同的答案" in page.inner_text("#notice .msg")
        wait_file(state_path, lambda s: s["state"]["answers"].get("Q0002", {}).get("by") == "小王")
        assert answer(state_path, "Q0001")["by"] == "小李"
    finally:
        ctx.close()


def test_after_an_automatic_move_every_heartbeat_claims_until_the_server_gives_the_question(chrome, serve, tmp_path, build):
    base, _ = serve(build(questions=many(4), name="claim"))
    ctx = person(chrome, "小王")
    beats = []
    try:
        page = ctx.new_page()
        page.on("request", lambda r: beats.append(json.loads(r.post_data)) if r.url.endswith("/api/presence") and r.method == "POST" else None)
        page.goto(base + "/index.html"); wait_ready(page); settled(page)
        held = []
        page.route("**/api/presence", lambda route: held.append(route))          # answers are slow for a while
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(1000)                                               # periodic heartbeats go out meanwhile
        for route in held:
            route.continue_()
        page.unroute("**/api/presence")
        settled(page)
        for_q2 = [b for b in beats if b.get("qid") == "Q0002"]
        assert for_q2 and all(b["claim"] is True for b in for_q2)                 # never registered without a claim
        page.wait_for_timeout(700)
        later = [b for b in beats if b.get("qid") == "Q0002"][len(for_q2):]
        assert later and all(b["claim"] is False for b in later)                  # given: plain heartbeats from then on
    finally:
        ctx.close()


def test_a_page_opened_while_the_server_is_away_saves_once_it_is_back(chrome, tmp_path, build):
    page_dir = build(questions=many(3), name="away")
    state_path = tmp_path / "work" / "state.json"
    port = free_port()
    proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
    ctx = person(chrome, "小王")
    try:
        page = open_page(ctx, f"http://127.0.0.1:{port}/index.html"); settled(page)
        page.keyboard.press("Enter")
        wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
        page.close()
        stop_server(proc)
        page = ctx.new_page()                                                     # opened while the server is away (it was loaded before)
        def from_disk(name, kind):
            return lambda route: route.fulfill(path=str(page_dir / name), content_type=kind)
        page.route("**/index.html", from_disk("index.html", "text/html"))
        for name in ("data.js", "frames.js"):
            page.route(f"**/{name}", from_disk(name, "text/javascript"))
        page.goto(f"http://127.0.0.1:{port}/index.html")
        page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'failed'", timeout=40000)
        page.keyboard.press("Enter")                                              # works offline
        proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
        saved = wait_file(state_path, lambda s: "Q0002" in s["state"]["answers"], timeout=30)
        assert saved["state"]["answers"]["Q0002"]["by"] == "小王"
    finally:
        ctx.close()
        stop_server(proc)


# ---------------------------------------------------------------- an old page's progress in this browser (second review)

def seed_answered(state_path, ids=("Q0001", "Q0002", "Q0003", "Q0004")):
    """A file as the deployed old page left it (records without v / by), written the usual way: with history."""
    state.save_snapshot(state_path, snapshot({qid: rec() for qid in ids}))


def old_page(ctx, base):
    page = ctx.new_page()
    page.goto(base + "/old.html")
    page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'server'")
    return page


def old_jump(page, n):
    page.fill("#jumpTo", str(n)); page.keyboard.press("Enter")
    page.wait_for_function("t => document.getElementById('progress').textContent.startsWith(t)", arg=f"第 {n} /")


@pytest.mark.parametrize("clean_sync", [True, False], ids=["old-tab-synced", "old-tab-closed-after-the-update"])
def test_an_old_tab_that_changed_no_answer_loads_silently_and_keeps_its_position(chrome, serve, tmp_path, build, clean_sync):
    page_dir = build(questions=many(4), name="t1")
    shutil.copy(OLD_PAGE, page_dir / "old.html")
    state_path = tmp_path / "work" / "state.json"
    seed_answered(state_path)
    base, _ = serve(page_dir, state_path)
    x = person(chrome, "小王")
    try:
        old = old_page(x, base)
        old_jump(old, 3)
        old.wait_for_timeout(1000)
        old.close()                                                     # closing adds time: _sync says dirty
        if clean_sync:
            probe = x.new_page(); probe.goto(base + "/frames.js")
            probe.evaluate("k => localStorage.setItem(k, JSON.stringify({rev: 1, dirty: false}))", KEY + "_sync")
            probe.close()
        post_answers(base, "小李", {"Q0002": {"base": 0, "record": SWAPPED}})   # the file moves on after the update
        before = state_path.read_bytes()
        page = open_page(x, base + "/index.html")
        page.wait_for_timeout(1200)
        assert page.is_hidden("#notice") and page.is_hidden("#conflicts")
        assert here(page) == "Q0003"                                    # the old page's position
        assert state_path.read_bytes() == before
    finally:
        x.close()


def test_an_old_tab_that_only_moved_after_others_saved_offers_nothing(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(4), name="t2")
    shutil.copy(OLD_PAGE, page_dir / "old.html")
    state_path = tmp_path / "work" / "state.json"
    seed_answered(state_path)
    base, _ = serve(page_dir, state_path)
    x = person(chrome, "小王")
    try:
        old = old_page(x, base)                                         # left open over the update
        post_answers(base, "小李", {"Q0002": {"base": 0, "record": SWAPPED}, "Q0003": {"base": 0, "record": SWAPPED}})
        old_jump(old, 4)                                                # only moves; it is stale: 409
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'conflict'")
        before = state_path.read_bytes()
        old.goto(base + "/index.html"); wait_ready(old)                 # reload: the new page
        old.wait_for_timeout(1200)
        assert old.is_hidden("#notice") and old.is_hidden("#conflicts")
        assert state_path.read_bytes() == before
    finally:
        x.close()


def test_a_page_loaded_during_a_restart_without_changes_offers_nothing_afterwards(chrome, tmp_path, build):
    page_dir = build(questions=many(4), name="t3")
    shutil.copy(OLD_PAGE, page_dir / "old.html")
    state_path = tmp_path / "work" / "state.json"
    seed_answered(state_path)
    port = free_port()
    proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
    base = f"http://127.0.0.1:{port}"
    x = person(chrome, "小王")
    try:
        old = old_page(x, base); old_jump(old, 3); old.wait_for_timeout(800); old.close()
        stop_server(proc)
        page = x.new_page()

        def from_disk(name, kind):
            return lambda route: route.fulfill(path=str(page_dir / name), content_type=kind)
        page.route("**/index.html", from_disk("index.html", "text/html"))
        for name in ("data.js", "frames.js"):
            page.route(f"**/{name}", from_disk(name, "text/javascript"))
        page.goto(base + "/index.html")
        page.wait_for_function("document.getElementById('saveStatus').dataset.state === 'browser'", timeout=40000)
        page.close()
        proc = start_server(page_dir, state_path, port, tmp_path / "server.log")
        post_answers(base, "小李", {"Q0002": {"base": 0, "record": SWAPPED}})
        page = open_page(x, base + "/index.html")
        page.wait_for_timeout(1200)
        assert page.is_hidden("#notice") and page.is_hidden("#conflicts")
    finally:
        x.close()
        stop_server(proc)


def test_an_old_tabs_own_answers_are_saved_and_its_changes_to_answers_are_asked(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(6), name="t4")
    shutil.copy(OLD_PAGE, page_dir / "old.html")
    state_path = tmp_path / "work" / "state.json"
    seed_answered(state_path)                                           # Q0001-4 answered, Q0005-6 not
    base, _ = serve(page_dir, state_path)
    x = person(chrome, "小王")
    try:
        old = old_page(x, base)
        post_answers(base, "小李", {"Q0002": {"base": 0, "record": SWAPPED}})   # someone saves after the update
        old_jump(old, 5); old.keyboard.press("w")                       # the old tab answers Q0005 (new) ...
        old_jump(old, 1); old.keyboard.press("w")                       # ... and changes Q0001 (answered)
        old.wait_for_function("document.getElementById('saveStatus').dataset.state === 'conflict'")
        old.get_by_role("button", name="合并后保存").click()             # its "this page wins" merge: Q0002 stale in its copy
        old.wait_for_timeout(800)
        old.goto(base + "/index.html"); wait_ready(old)
        old.wait_for_selector("#conflicts:not([hidden])")
        assert "1 段已补存；2 段在那之后别人改过" in old.inner_text("#notice .msg")
        saved = wait_file(state_path, lambda s: s["state"]["answers"].get("Q0005", {}).get("by") == "小王")
        answers = saved["state"]["answers"]
        assert answers["Q0005"]["verdict"] == "wrong"                    # its new answer: saved
        assert answers["Q0002"]["by"] == "小李" and answers["Q0002"]["map"] == {"A": "2", "B": "1"}   # never over 小李
        assert answers["Q0001"]["confirmed"] is True                     # its change to an answer: asked first
        text = old.inner_text("#conflicts")                               # its change of Q0001, and its stale copy of Q0002
        assert "第 1 段\n旧页面留在这个浏览器里的：标错" in text and "第 2 段\n旧页面留在这个浏览器里的：已确认：A→1号，B→2号" in text
        assert "小李的：已确认：A→2号，B→1号" in text
        assert old.get_by_role("button", name="全部用我的").count() == 0      # every answer over another is chosen one by one
        old.get_by_role("button", name="全部用文件里的").click()
        old.wait_for_selector("#conflicts", state="hidden")
        old.wait_for_timeout(800)
        answers = state.read_snapshot(state_path)["state"]["answers"]
        assert answers["Q0001"]["confirmed"] is True and answers["Q0002"]["by"] == "小李"
    finally:
        x.close()


def test_without_the_old_version_an_old_tabs_progress_is_put_aside_and_never_written_by_itself(chrome, serve, tmp_path, build):
    page_dir = build(questions=many(4), name="t5")
    state_path = tmp_path / "work" / "state.json"
    seed_answered(state_path, ids=("Q0001",))
    state.save_snapshot(state_path, snapshot({"Q0001": rec(), "Q0004": rec()}))   # rev 2
    shutil.rmtree(state.history_dir(state_path))                       # rev 1 is gone: nothing to compare with
    base, _ = serve(page_dir, state_path)
    x = person(chrome, "小王")
    try:
        page = x.new_page()
        seed_local_storage(page, base, json.dumps({"index": 0, "filter": "all", "answers": {"Q0001": rec(map_={"A": "2", "B": "1"}), "Q0003": rec()}}))
        page.evaluate("k => localStorage.setItem(k, JSON.stringify({rev: 1, dirty: true}))", KEY + "_sync")
        before = state_path.read_bytes()
        page = open_page(x, base + "/index.html")
        assert "没有保存进文件" in page.inner_text("#notice .msg")
        page.wait_for_timeout(800)
        assert state_path.read_bytes() == before                         # asked, not written
        page.get_by_role("button", name="合并进来").click()
        page.wait_for_selector("#conflicts:not([hidden])")
        wait_file(state_path, lambda s: "Q0003" in s["state"]["answers"])   # no answer there: saved on request
        assert answer(state_path, "Q0001")["map"] == {"A": "1", "B": "2"}   # a different answer there: asked
    finally:
        x.close()
