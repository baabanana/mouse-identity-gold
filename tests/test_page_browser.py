"""The check page in a real browser (the locally installed Google Chrome through playwright).

Skipped cleanly when playwright, Chrome or ffmpeg is missing. All data is synthetic and built here.
"""
from __future__ import annotations

import copy
import functools
import http.server
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from idgold import server as gold_server
from idgold import state
from idgold.tools import ffmpeg_exe

pytestmark = pytest.mark.browser

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright is not installed (uv sync --group browser)")

WEB_INDEX = Path(__file__).resolve().parents[1] / "idgold" / "web" / "index.html"
META = {"session": "sess1", "hour": "2026-01-02_03h", "f0": 0, "f1": 99, "seed": 7}
KEY = "gold_check_sess1_2026-01-02_03h_seed7"
HEADER = re.compile(r"已确认 (\d+)，标错 (\d+)，改过 (\d+)")


def question(qid, model=None, flags=(), verify=None, proposal=None):
    q = {
        "id": qid, "clip": f"clips/{qid}.mp4", "seconds": 1.0,
        "in": [{"label": "A", "colour": "#ff9600"}, {"label": "B", "colour": "#ff5a5a"}],
        "out": [{"label": "1", "colour": "#c8a03c"}, {"label": "2", "colour": "#f0dc28"}],
        "flags": list(flags),
        "boxes": {"in": [{"label": "A", "box": [100, 100, 80, 80]}, {"label": "B", "box": [300, 300, 80, 80]}],
                  "out": [{"label": "1", "box": [110, 110, 80, 80]}, {"label": "2", "box": [310, 310, 80, 80]}]},
    }
    if model is not None:
        q["model"] = {"map": model, "note": "synthetic note " + qid}
    if verify is not None:
        q["verify"] = verify
    if proposal is not None:
        q["proposal"] = proposal
    return q


def base_questions():
    return [
        question("Q0001", model={"A": "1", "B": "2"}, flags=["high"]),
        question("Q0002", model={"A": "2", "B": "1"}, flags=["tracker"]),
        question("Q0003", flags=["no_model"]),                      # no pre-answer for this one
    ]


def frames():
    flat = [0, 100, 100, 80, 80, 1, 300, 300, 80, 80]
    one = {"in": [{"label": "A", "t": 0, "to": 5}, {"label": "B", "t": 1, "to": 5}], "out": [{"label": "1", "t": 0, "from": 10}, {"label": "2", "t": 1, "from": 10}], "f": [flat] * 20}
    return {"Q0001": one, "Q0002": one, "Q0003": one}


def build_page(root: Path, clip_dir: Path, questions=None, blind_ids=None, name="page") -> Path:
    page = root / name
    page.mkdir(parents=True)
    shutil.copy(WEB_INDEX, page / "index.html")
    (page / "data.js").write_text("window.GOLD = " + json.dumps({"meta": META, "questions": questions or base_questions()}) + ";\n", encoding="utf-8")
    (page / "frames.js").write_text("window.GOLD_FRAMES = " + json.dumps(frames()) + ";\n", encoding="utf-8")
    if blind_ids is not None:
        (page / "blind.js").write_text("window.GOLD_BLIND = " + json.dumps({"ids": blind_ids}) + ";\n", encoding="utf-8")
    clips = page / "clips"
    clips.mkdir()
    for clip in clip_dir.iterdir():
        shutil.copy(clip, clips / clip.name)
    return page


@pytest.fixture(scope="module")
def clip_dir(tmp_path_factory):
    """Three 1-second 640x640 clips made with ffmpeg, once per module (skips the module without ffmpeg)."""
    try:
        exe = ffmpeg_exe()
    except RuntimeError:
        pytest.skip("ffmpeg is not installed")
    directory = tmp_path_factory.mktemp("clips")
    result = subprocess.run([exe, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x640:rate=30", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(directory / "Q0001.mp4")], capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip("ffmpeg cannot encode the test clip: " + result.stderr.strip()[:200])
    for qid in ("Q0002", "Q0003"):
        shutil.copy(directory / "Q0001.mp4", directory / f"{qid}.mp4")
    return directory


@pytest.fixture()
def build(tmp_path, clip_dir):
    return lambda **kwargs: build_page(tmp_path, clip_dir, **kwargs)


@pytest.fixture(scope="module")
def chrome():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception as error:  # Chrome not installed, or cannot start here
            pytest.skip(f"Google Chrome is not available to playwright: {str(error).splitlines()[0]}")
        yield browser
        browser.close()


@pytest.fixture()
def serve(tmp_path):
    """serve(page_dir) -> (base url, state file path); stops every server at the end of the test."""
    started = []

    def start(page: Path, state_path: Path | None = None):
        state_path = state_path or tmp_path / "work" / "state.json"
        srv = gold_server.make_server(page, state_path, "127.0.0.1", 0)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        started.append((srv, thread))
        return f"http://127.0.0.1:{srv.server_address[1]}", state_path

    yield start
    for srv, thread in started:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


# Every page in these tests already has an annotator name (the page asks for one the first time it talks to a server,
# test_page_multi.py tests that) and polls the server every 0.3 s instead of every 3 s.
INIT = "try { if (!localStorage.getItem('idgold_name')) localStorage.setItem('idgold_name', '测试员'); } catch (e) {} window.IDGOLD_POLL_MS = 300;"


def new_context(chrome, name_and_poll=True):
    ctx = chrome.new_context(accept_downloads=True)
    ctx.set_default_timeout(15000)
    if name_and_poll:
        ctx.add_init_script(INIT)
    return ctx


@pytest.fixture()
def context(chrome):
    ctx = new_context(chrome)
    yield ctx
    ctx.close()


def wait_ready(page):
    """Progress loaded and the header drawn (on the "done" screen there are no rows)."""
    page.wait_for_function("document.getElementById('saveStatus').dataset.state !== 'loading' && document.getElementById('progress').textContent.includes('已确认')")


def open_page(context, url):
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    wait_ready(page)
    page.errors = errors
    return page


def seed_local_storage(page, base, value):
    """Put progress in the old key as the old page would have, without running the check page (it saves on unload)."""
    page.goto(base + "/frames.js")
    page.evaluate("([key, value]) => localStorage.setItem(key, value)", [KEY, value])


def counts(page):
    match = HEADER.search(page.inner_text("#progress"))
    assert match, page.inner_text("#progress")
    return tuple(int(x) for x in match.groups())


def wait_saved(page, rev=1):
    """The status turns to "pending" in the same event that changes something, so waiting for "server" waits for that change."""
    page.wait_for_function("rev => { const el = document.getElementById('saveStatus'); return el.dataset.state === 'server' && Number(el.dataset.rev) >= rev; }", arg=rev)


def wait_file(path: Path, check, timeout=10.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        if path.exists():
            last = json.loads(path.read_text(encoding="utf-8"))
            if check(last):
                return last
        time.sleep(0.1)
    raise AssertionError(f"{path} never reached the expected content; last: {last}")


def snapshot(answers, key=KEY, index=0):
    return {"key": key, "savedAt": "2026-01-02T03:04:05.000Z", "state": {"index": index, "filter": "all", "answers": answers}}


def rec(confirmed=True, changed=False, verdict=None, ms=1500, map_=None):
    out = {"map": map_ or {"A": "1", "B": "2"}, "ms": ms, "confirmed": confirmed, "changed": changed}
    out["verdict"] = verdict or ("right" if confirmed else None)
    if out["verdict"] is None:
        del out["verdict"]
    return out


def import_file(page, tmp_path: Path, value, name="incoming.json"):
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    page.evaluate("document.getElementById('notice').hidden = true")      # so that the wait below sees the new message
    page.set_input_files("#importFile", str(path))
    page.wait_for_function("document.getElementById('notice') && !document.getElementById('notice').hidden")
    return page.inner_text("#notice .msg")


# ---------------------------------------------------------------- tests

def test_import_snapshot_shows_counts_and_reaches_the_server_file(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    assert page.get_attribute("#saveStatus", "data-state") == "server"
    assert counts(page) == (0, 0, 0)
    old = snapshot({
        "Q0001": rec(changed=True),
        "Q0002": rec(confirmed=False, verdict="wrong"),
        "Q0003": rec(confirmed=False),                        # neither: dropped, like the old page did on load
        "Q0099": rec(),                                       # not a question of this page
    }, index=3)
    message = import_file(page, tmp_path, old)
    assert "导入 2 条" in message and "已确认 1，标错 1，改过 1" in message and "4 条" in message
    assert counts(page) == (1, 1, 1)
    wait_saved(page)
    saved = wait_file(state_path, lambda s: s.get("rev", 0) >= 1)
    assert state.summary(saved) == {"confirmed": 1, "wrong": 1, "changed": 1, "ms_total": 3000}
    assert saved["key"] == KEY and set(saved["state"]["answers"]) == {"Q0001", "Q0002"}
    assert page.errors == []


def test_import_replaces_same_questions_keeps_the_rest_and_refuses_other_pages(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    import_file(page, tmp_path, snapshot({"Q0001": rec(), "Q0002": rec()}))
    assert counts(page) == (2, 0, 0)
    export = {"meta": META, "exportedAt": "2026-01-02T03:04:05.000Z", "answers": {
        "Q0002": {"map": {"A": "2", "B": "1"}, "model": None, "verify": None, "proposal": None, "verdict": "wrong", "changed": False, "ms": 10},
        "Q0003": {"map": {"A": "1", "B": "2"}, "model": None, "verify": None, "proposal": None, "verdict": "right", "changed": True, "ms": 20}}}
    message = import_file(page, tmp_path, export, "export.json")
    assert "已确认 1，标错 1，改过 1" in message
    assert counts(page) == (2, 1, 1)                          # Q0001 kept, Q0002 replaced by "wrong", Q0003 added

    for name, bad in (("key.json", snapshot({}, key="gold_check_other_2026-01-02_03h_seed7")),
                      ("meta.json", {**export, "meta": {**META, "seed": 8}}),
                      ("blind.json", snapshot({"Q0001": rec()}, key=KEY + "_blind")),
                      ("blindexport.json", {**export, "mode": "blind"}),
                      ("what.json", {"hello": 1})):
        message = import_file(page, tmp_path, bad, name)
        assert "导入失败" in message, (name, message)
        assert page.get_attribute("#notice", "data-kind") == "error"
        assert counts(page) == (2, 1, 1)                      # nothing changed
    page.set_input_files("#importFile", files=[{"name": "x.json", "mimeType": "application/json", "buffer": b"{nope"}])
    page.wait_for_function("document.querySelector('#notice .msg').textContent.includes('不是有效的 JSON')")


def test_enter_and_w_are_saved_to_the_file_and_restored_in_a_fresh_browser(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    assert page.is_disabled("#next") is False                              # Q0001 is prefilled
    page.keyboard.press("Enter")                                           # Q0001 correct
    wait_saved(page)
    saved = wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
    first = saved["state"]["answers"]["Q0001"]
    assert first["confirmed"] is True and first["verdict"] == "right" and first["changed"] is False and first["map"] == {"A": "1", "B": "2"}
    assert counts(page) == (1, 0, 0) and "第 2 / 3 段" in page.inner_text("#progress")

    page.click('.row:nth-child(1) .opt[data-value="1"]')                   # Q0002: change A to 1 (B loses its 1... then must be completed)
    page.click('.row:nth-child(2) .opt[data-value="2"]')
    page.keyboard.press("Enter")
    wait_saved(page)
    assert counts(page) == (2, 0, 1)                                       # changed against the prefill

    page.keyboard.press("w")                                               # Q0003 marked wrong (it has no prefill at all)
    wait_saved(page)
    saved = wait_file(state_path, lambda s: "Q0003" in s["state"]["answers"])
    assert saved["state"]["answers"]["Q0003"]["verdict"] == "wrong" and saved["state"]["answers"]["Q0002"]["changed"] is True
    assert state.summary(saved)["confirmed"] == 2 and state.summary(saved)["wrong"] == 1
    saved = state.read_snapshot(state_path)
    assert saved["rev"] >= 1 and len(list(state.history_dir(state_path).iterdir())) == saved["rev"]    # every save left a history copy

    fresh = new_context(chrome)                                            # empty browser storage: only the server file has the progress
    try:
        again = open_page(fresh, base + "/index.html")
        assert counts(again) == (2, 1, 1)
        assert "已保存到文件" in again.inner_text("#saveStatus")
    finally:
        fresh.close()
    page.reload()                                                          # and in the same browser
    wait_ready(page)
    assert counts(page) == (2, 1, 1)


def test_a_question_without_prefill_needs_an_answer_before_enter(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    page.click("#jumpTo")
    page.fill("#jumpTo", "3")
    page.keyboard.press("Enter")
    page.wait_for_function("document.getElementById('progress').textContent.startsWith('第 3 / 3 段')")
    assert page.is_disabled("#next")
    assert page.locator("#rows .row.empty").count() == 2
    page.keyboard.press("Enter")                                           # nothing to confirm yet
    assert "第 3 / 3 段" in page.inner_text("#progress") and counts(page) == (0, 0, 0)
    page.keyboard.press("2")                                               # letter A (the open one) -> 2
    page.keyboard.press("b")                                               # select row B ...
    page.keyboard.press("1")                                               # ... -> 1
    assert not page.is_disabled("#next")
    page.keyboard.press("Enter")
    wait_saved(page)
    saved = wait_file(state_path, lambda s: "Q0003" in s["state"]["answers"])
    assert saved["state"]["answers"]["Q0003"]["map"] == {"A": "2", "B": "1"}
    page.wait_for_selector("#done", state="visible")                       # last question confirmed: the "done" screen
    page.keyboard.press("z")                                               # Z goes back
    page.wait_for_selector("#rows .row")


def test_u_x_q_keys(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    page.keyboard.press("q")                                               # whole clip unclear
    assert page.locator('.opt.picked[data-value="unclear"]').count() == 2
    page.keyboard.press("b")
    page.keyboard.press("x")                                               # B: gone
    assert page.locator('.row:nth-child(2) .opt.picked').get_attribute("data-value") == "gone"
    page.keyboard.press("Enter")
    wait_file(state_path, lambda s: s["state"]["answers"].get("Q0001", {}).get("map") == {"A": "unclear", "B": "gone"})
    page.keyboard.press("z")                                               # back to Q0001
    page.wait_for_function("document.getElementById('progress').textContent.startsWith('第 1 / 3 段')")


def test_status_text_without_the_server_and_progress_kept_in_the_browser(chrome, context, build):
    page_dir = build(name="p1")
    class Quiet(http.server.SimpleHTTPRequestHandler):                      # plain static files: no /api/state
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(page_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        page = open_page(context, f"http://127.0.0.1:{httpd.server_address[1]}/index.html")
        assert page.get_attribute("#saveStatus", "data-state") == "browser" and "这个浏览器" in page.inner_text("#saveStatus")
        page.keyboard.press("Enter")
        assert counts(page) == (1, 0, 0)
        page.reload()
        wait_ready(page)
        assert counts(page) == (1, 0, 0)                                    # localStorage under the old key format
        stored = page.evaluate(f"JSON.parse(localStorage.getItem('{KEY}'))")
        assert stored["answers"]["Q0001"]["confirmed"] is True and stored["index"] == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_old_browser_progress_under_the_old_key_is_picked_up_and_pushed_to_a_new_server_file(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = context.new_page()
    seed_local_storage(page, base, json.dumps({"index": 1, "filter": "all", "answers": {"Q0001": rec(changed=True)}}))
    page.goto(base + "/index.html")
    wait_ready(page)
    assert counts(page) == (1, 0, 1)
    wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])


def test_a_question_saved_elsewhere_first_is_a_conflict_with_both_answers_and_other_questions_still_save(chrome, context, serve, tmp_path, build):
    """Replaces the old whole-file conflict (409, "merge, this page wins"): now only the question both changed is held
    back, both answers are shown with who saved them, and nothing is lost whichever is chosen (2026-11-27)."""
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    other = new_context(chrome)
    try:
        other.add_init_script("localStorage.setItem('idgold_name', '小李')")
        peer = open_page(other, base + "/index.html?x=1")
        peer.fill("#jumpTo", "1")                                             # explicitly on Q0001 too
        peer.keyboard.press("Enter")
        peer.wait_for_function("document.getElementById('progress').textContent.startsWith('第 1 / 3 段')")
        peer.keyboard.press("w")                                            # Q0001 marked wrong there first
        wait_saved(peer)
    finally:
        other.close()
    page.keyboard.press("Enter")                                            # here Q0001 is confirmed, based on version 0
    page.wait_for_selector("#conflicts:not([hidden])")
    assert page.get_attribute("#saveStatus", "data-state") == "conflict" and "1 段冲突" in page.inner_text("#saveStatus")
    text = page.inner_text("#conflicts")
    assert "第 1 段" in text and "你的：已确认：A→1号，B→2号（测试员" in text and "小李的：标错：A→1号，B→2号" in text
    assert counts(page) == (1, 0, 0)                                        # the local answer is still there
    assert wait_file(state_path, lambda s: True)["state"]["answers"]["Q0001"]["verdict"] == "wrong"   # the file keeps the first
    here = "Q%04d" % int(re.match(r"第 (\d+) /", page.inner_text("#progress")).group(1))   # Q0002, or Q0003 when 小李's page still counts as there
    page.keyboard.press("w")                                                # another question saves as usual
    wait_file(state_path, lambda s: s["state"]["answers"].get(here, {}).get("by") == "测试员")
    page.get_by_role("button", name="用我的").click()
    page.wait_for_selector("#conflicts", state="hidden")
    merged = wait_file(state_path, lambda s: s["state"]["answers"]["Q0001"].get("verdict") == "right")
    assert merged["state"]["answers"]["Q0001"]["by"] == "测试员" and merged["state"]["answers"]["Q0001"]["v"] == 2
    log = [json.loads(line) for line in state.log_path(state_path).read_text(encoding="utf-8").splitlines()]
    assert any(e["result"] == "conflict" and e["q"] == "Q0001" and e["theirs"]["state"] == "wrong" and e["mine"]["state"] == "confirmed" for e in log)
    assert page.errors == []


def test_unsynced_browser_progress_is_stashed_and_can_be_merged_back(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    state.save_snapshot(state_path, snapshot({"Q0002": rec(map_={"A": "2", "B": "1"})}))     # the file already has progress
    page = context.new_page()
    seed_local_storage(page, base, json.dumps({"index": 1, "filter": "all", "answers": {"Q0001": rec()}}))   # the browser has a different record that was never synced
    page.goto(base + "/index.html")
    wait_ready(page)
    assert counts(page) == (1, 0, 0) and "Q0002" in json.dumps(wait_file(state_path, lambda s: True))   # the file wins
    assert "没有保存进文件" in page.inner_text("#notice .msg")
    page.get_by_role("button", name="合并进来").click()
    assert counts(page) == (2, 0, 0)
    wait_file(state_path, lambda s: set(s["state"]["answers"]) == {"Q0001", "Q0002"})


def test_a_deleted_state_file_is_not_silently_refilled_from_the_browser(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    page.keyboard.press("Enter")
    wait_saved(page)
    wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])
    page.close()
    shutil.rmtree(state_path.parent)                                        # someone starts over with an empty work folder
    again = open_page(context, base + "/index.html")
    assert counts(again) == (0, 0, 0) and not state_path.exists()           # the file is the truth: nothing is written back by itself
    assert "没有保存进文件" in again.inner_text("#notice .msg")
    again.get_by_role("button", name="合并进来").click()                       # ... unless asked to
    assert counts(again) == (1, 0, 0)
    wait_file(state_path, lambda s: "Q0001" in s["state"]["answers"])


def test_export_and_download_state_files(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    page.keyboard.press("Enter")
    page.keyboard.press("w")
    wait_saved(page)
    with page.expect_download() as info:
        page.click("#export")
    export = json.loads(Path(info.value.path()).read_text(encoding="utf-8"))
    assert export["meta"] == META and set(export["answers"]) == {"Q0001", "Q0002"}
    assert export["answers"]["Q0001"]["verdict"] == "right" and export["answers"]["Q0002"]["verdict"] == "wrong"
    assert set(export["answers"]["Q0001"]) == {"map", "model", "verify", "proposal", "verdict", "changed", "ms"}
    assert export["answers"]["Q0001"]["model"] == {"A": "1", "B": "2"} and export["answers"]["Q0001"]["verify"] is None
    with page.expect_download() as info:
        page.click("#exportState")
    downloaded = json.loads(Path(info.value.path()).read_text(encoding="utf-8"))
    assert downloaded["key"] == KEY and downloaded["state"]["answers"].keys() == {"Q0001", "Q0002"}
    assert state.summary(downloaded) == state.summary(json.loads(state_path.read_text(encoding="utf-8")))
    assert state.load_any(Path(info.value.path()))["key"] == KEY            # python reads the page's file

    base2, _ = serve(build(name="p2"), tmp_path / "work2" / "state.json")   # another machine: import the downloaded file
    other = open_page(context, base2 + "/index.html")
    import_file(other, tmp_path, downloaded, "moved.json")
    assert counts(other) == (1, 1, 0)


def test_blind_mode(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1", blind_ids=["Q0002", "Q0003"]))
    page = open_page(context, base + "/index.html?mode=blind")
    assert page.is_visible("#blindBanner") and "盲答" in page.title() and "盲答" in page.inner_text("h1")
    assert "第 1 / 2 段" in page.inner_text("#progress")                      # only the ids of blind.js
    assert page.locator("#rows .row.empty").count() == 2                     # no prefill (Q0002 has a model answer)
    assert page.locator(".opt.bymodel, .opt.byverify, .badge").count() == 0
    assert page.is_hidden("#badges")
    assert page.inner_text("#note") == ""
    assert page.locator("#filter option").evaluate_all("o => o.map(x => x.value)") == ["all", "todo", "wrong"]
    assert page.is_disabled("#next")
    page.keyboard.press("1")
    page.keyboard.press("2")
    page.keyboard.press("Enter")
    wait_saved(page)
    blind_file = state_path.with_name("state.blind.json")
    saved = wait_file(blind_file, lambda s: "Q0002" in s["state"]["answers"])
    assert saved["key"] == KEY + "_blind" and saved["state"]["answers"]["Q0002"]["changed"] is False
    assert not state_path.exists()                                           # main progress untouched

    normal = open_page(context, base + "/index.html")
    assert counts(normal) == (0, 0, 0) and page.is_visible("#blindBanner") and normal.is_hidden("#blindBanner")
    assert normal.locator(".opt.bymodel").count() == 2                       # the normal page still prefills
    again = open_page(context, base + "/index.html?mode=blind")              # blind progress comes back from its own file
    assert counts(again) == (1, 0, 0)
    with again.expect_download() as info:
        again.click("#export")
    assert json.loads(Path(info.value.path()).read_text(encoding="utf-8"))["mode"] == "blind"


def test_blind_ids_that_match_nothing_say_so(chrome, context, serve, tmp_path, build):
    base, state_path = serve(build(name="p1", blind_ids=["Q9999"]))
    page = context.new_page()
    page.goto(base + "/index.html?mode=blind")
    page.wait_for_function("document.getElementById('doneTitle').textContent.includes('没有可检查的段')")
    assert page.is_visible("#done") and page.is_hidden("#work") and not state_path.exists()


def overlay_at(page, k):
    """Pause the clip at overlay frame k (the first 12 clip frames are the held first frame) and read what was drawn."""
    page.evaluate("t => { const v = document.getElementById('video'); v.pause(); v.currentTime = t; }", (k + 12) / 30 + 0.001)
    page.wait_for_function("() => { const v = document.getElementById('video'); return !v.seeking && v.readyState >= 2; }")
    page.wait_for_timeout(150)                                               # a few animation frames
    labels = json.loads(page.get_attribute("#videoOverlay", "data-labels") or "[]")
    pixels = page.evaluate("() => { const c = document.getElementById('videoOverlay'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i]) n += 1; return n; }")
    return {item["key"]: item for item in labels}, pixels


def test_blind_mode_draws_letters_and_numbers_only_in_the_label_windows(chrome, context, serve, tmp_path, build):
    """Plain clips (idgold render --no-labels) carry no labels: blind mode draws the start letters and the end numbers
    itself, in their windows only (frames.js: start labels to k = 5, end labels from k = 10), with no following colour."""
    base, _ = serve(build(name="p1"))
    page = open_page(context, base + "/index.html?mode=blind")
    page.wait_for_function("document.getElementById('video').readyState >= 2")
    assert page.is_visible("#videoOverlay")
    labels, pixels = overlay_at(page, 2)                                     # start window: letters in their colours
    assert {k: (v["text"], v["colour"]) for k, v in labels.items()} == {"A": ("A", "#ff9600"), "B": ("B", "#ff5a5a")} and pixels > 0
    labels, pixels = overlay_at(page, 7)                                     # in between: nothing at all
    assert labels == {} and pixels == 0
    labels, pixels = overlay_at(page, 15)                                    # end window: numbers in their own colours, no letters
    assert {k: (v["text"], v["colour"]) for k, v in labels.items()} == {"1": ("1", "#c8a03c"), "2": ("2", "#f0dc28")} and pixels > 0
    page.keyboard.press("1")                                                 # an answer does not show up on the clip
    labels, _ = overlay_at(page, 15)
    assert {v["text"] for v in labels.values()} == {"1", "2"}

    normal = open_page(context, base + "/index.html")                       # the normal page: colours follow the mice
    normal.wait_for_function("document.getElementById('video').readyState >= 2")
    labels, pixels = overlay_at(normal, 7)
    assert labels == {} and pixels > 0
    labels, _ = overlay_at(normal, 15)
    assert {v["text"] for v in labels.values()} == {"A 1号", "B 2号"}


def test_page_without_review_data_hides_review_things(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    values = page.locator("#filter option").evaluate_all("o => o.map(x => x.value)")
    assert values == ["all", "todo", "important", "wrong"]                           # no verify / unsure filters
    heading = page.inner_text("#heading")
    assert "复核" not in heading and "模型第一轮" in heading
    assert page.locator(".badge").all_inner_texts() == ["模型把握高"]
    assert "复核" not in page.inner_text("#note") and page.inner_text("#note").startswith("模型说明：")
    assert page.locator(".opt.byverify").count() == 0 and page.locator(".opt.bymodel").count() == 2
    assert page.evaluate("getComputedStyle(document.querySelector('.opt.bymodel'), '::after').content") == '"模型"'


def test_page_with_review_data_shows_review_things(chrome, context, serve, tmp_path, build):
    questions = base_questions()
    questions[0]["verify"] = {"map": {"A": {"verdict": "wrong", "answer": "2"}, "B": {"verdict": "ok", "answer": "2"}}, "note": "synthetic verify note", "confidence": "medium"}
    questions[0]["proposal"] = {"A": "2", "B": "1"}
    questions[0]["flags"] = ["high", "verify_wrong"]
    questions[1]["flags"] = ["tracker", "still_unsure"]
    base, _ = serve(build(questions=questions, name="p1"))
    page = open_page(context, base + "/index.html")
    values = page.locator("#filter option").evaluate_all("o => o.map(x => x.value)")
    assert values == ["all", "todo", "important", "wrong", "verify", "unsure"]
    assert "复核后" in page.inner_text("#heading")
    assert sorted(page.locator(".badge").all_inner_texts()) == ["复核：有问题", "模型把握高"]
    assert "一轮：" in page.inner_text("#note") and "复核：synthetic verify note" in page.inner_text("#note")
    assert page.locator(".opt.byverify").count() == 1
    assert page.locator('.opt.picked').evaluate_all("o => o.map(x => x.dataset.letter + x.dataset.value)") == ["A2", "B1"]   # prefilled with the proposal
    page.select_option("#filter", "unsure")                                  # moves to the first question the filter allows
    assert "第 2 / 3 段" in page.inner_text("#progress")
    page.keyboard.press("Enter")                                             # Q0002 confirmed, prefill = model: unchanged
    assert counts(page)[0] == 1


def test_page_without_any_model_answers(chrome, context, serve, tmp_path, build):
    questions = [question(f"Q000{i}", flags=["no_model"]) for i in (1, 2, 3)]
    base, _ = serve(build(questions=questions, name="p1"))
    page = open_page(context, base + "/index.html")
    assert page.locator("#rows .row.empty").count() == 2 and page.locator(".badge").count() == 0
    assert "没有预填" in page.inner_text("#heading") and "复核" not in page.inner_text("#heading")
    assert page.locator("#filter option").evaluate_all("o => o.map(x => x.value)") == ["all", "todo", "wrong"]
    assert "重点段" not in page.inner_text("#progress")
    page.keyboard.press("1"); page.keyboard.press("2"); page.keyboard.press("Enter")
    assert counts(page) == (1, 0, 0)                                         # "changed" means changed against a prefill: there is none


def test_time_and_jump_and_speed_controls(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="p1"))
    page = open_page(context, base + "/index.html")
    page.click('[data-rate="0.25"]')
    assert page.evaluate("document.getElementById('video').playbackRate") == 0.25
    page.click("#toggle")
    assert page.evaluate("document.getElementById('video').paused") is True and page.inner_text("#toggle") == "播放"
    page.keyboard.press(" ")
    assert page.evaluate("document.getElementById('video').paused") is False
    page.keyboard.press("Enter")
    assert "平均每段" in page.inner_text("#timing")
    page.fill("#jumpTo", "1")
    page.click("#jumpGo")
    assert "第 1 / 3 段" in page.inner_text("#progress")
    page.keyboard.press("w")
    page.wait_for_function("document.getElementById('progress').textContent.includes('标错 1')")


def test_todo_filter_skips_confirmed_questions(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="todo"))
    page = open_page(context, base + "/index.html")
    import_file(page, tmp_path, snapshot({"Q0001": rec()}, index=0))
    assert counts(page) == (1, 0, 0)
    page.select_option("#filter", "todo")
    page.wait_for_function("document.getElementById('progress').textContent.includes('第 2 / 3 段')")
    page.keyboard.press("Enter")                                   # Q0002 is pre-filled: confirm it
    page.wait_for_function("document.getElementById('progress').textContent.includes('第 3 / 3 段')")
    assert counts(page)[0] == 2
    page.keyboard.press("z")                                       # back: skips nothing that is still open before Q0003
    page.wait_for_function("document.getElementById('progress').textContent.includes('第 3 / 3 段')")
    assert page.errors == []


# ---------------------------------------------------------------- the end of a filter (bug of 2026-11-26)

def six_questions():
    """Q0001..Q0006, all pre-filled (Enter confirms); the even ones differ from the tracker (important)."""
    out = []
    for n in range(1, 7):
        q = question(f"Q000{n}", model={"A": "1", "B": "2"}, flags=["tracker"] if n % 2 == 0 else ["high"])
        q["clip"] = "clips/Q0001.mp4"
        out.append(q)
    return out


def where(page):
    return page.inner_text("#progress").split("，")[0]


def wait_where(page, text):
    page.wait_for_function("t => document.getElementById('progress').textContent.startsWith(t)", arg=text)


def done_texts(page):
    page.wait_for_selector("#done", state="visible")
    return page.inner_text("#doneTitle"), page.inner_text("#doneText"), (None if page.is_hidden("#doneGo") else page.inner_text("#doneGo"))


def test_switching_filter_at_the_end_lands_on_the_first_open_question(chrome, context, serve, tmp_path, build):
    """The user's sequence: finish the only wrong one under "wrong" (end page), switch to "todo": the page must land on
    the first question not confirmed yet instead of staying on the end page and calling every question the last one."""
    base, state_path = serve(build(questions=six_questions(), name="end"))
    page = open_page(context, base + "/index.html")
    import_file(page, tmp_path, snapshot({"Q0001": rec(), "Q0002": rec(), "Q0004": rec(confirmed=False, verdict="wrong")}))
    page.select_option("#filter", "wrong")
    wait_where(page, "第 4 / 6 段")
    page.keyboard.press("Enter")                                     # the wrong one fixed: nothing after it for this filter
    title, text, button = done_texts(page)
    assert "看完了" not in title and "「只看标错的」下没有还没确认的段了" in title
    assert "这个筛选下还剩 0 段没确认；全部 6 段里还剩 3 段没确认" in text
    assert button == "改看「只看还没确认的」，跳到第 3 段（回车）"

    page.select_option("#filter", "todo")                            # the bug: this used to stay on the end page
    wait_where(page, "第 3 / 6 段")
    assert page.is_visible("#work") and page.is_hidden("#done")

    page.fill("#jumpTo", "6")                                        # go to the last one and confirm it: Q0003 and Q0005 are still open
    page.keyboard.press("Enter")
    wait_where(page, "第 6 / 6 段")
    page.keyboard.press("Enter")
    title, text, button = done_texts(page)
    assert "看完了" not in title and title == "到结尾了：「只看还没确认的」前面还有 2 段没确认"
    assert "全部 6 段里还剩 2 段没确认" in text and button == "跳到第 3 段（回车）"
    page.keyboard.press("z")                                         # back from the end goes to the last open one ...
    wait_where(page, "第 5 / 6 段")
    page.keyboard.press("Enter")                                     # ... confirming it is not "done" either
    title, _, button = done_texts(page)
    assert title == "到结尾了：「只看还没确认的」前面还有 1 段没确认" and button == "跳到第 3 段（回车）"
    page.keyboard.press("Enter")                                     # Enter on the end page = its button
    wait_where(page, "第 3 / 6 段")
    page.keyboard.press("Enter")                                     # the last open one
    title, text, button = done_texts(page)
    assert title == "这一轮看完了：全部 6 段都确认过了" and button is None and "导出结果" in text
    page.keyboard.press("Enter")                                     # nothing left: Enter does nothing
    assert page.is_visible("#done")
    saved = wait_file(state_path, lambda s: len(s["state"]["answers"]) == 6 and all(r.get("confirmed") for r in s["state"]["answers"].values()))
    assert saved["key"] == KEY
    assert page.errors == []


def test_a_page_saved_at_the_end_reopens_with_what_is_left(chrome, context, serve, tmp_path, build):
    """rec1 was saved at index = number of questions under "important": a reload shows the open ones, not "done"."""
    page_dir = build(questions=six_questions(), name="reload")
    state_path = tmp_path / "work" / "state.json"
    state.save_snapshot(state_path, snapshot({"Q0002": rec(), "Q0006": rec()}, index=6) | {"state": {"index": 6, "filter": "important", "answers": {"Q0002": rec(), "Q0006": rec()}}})
    base, _ = serve(page_dir, state_path)
    page = context.new_page()                                        # the position is the browser's own (2026-11-27)
    seed_local_storage(page, base, json.dumps({"index": 6, "filter": "important", "answers": {}}))
    page = open_page(context, base + "/index.html")
    assert page.input_value("#filter") == "important"
    title, text, button = done_texts(page)
    assert title == "到结尾了：「只看重点段」前面还有 1 段没确认" and "全部 6 段里还剩 4 段没确认" in text
    assert button == "跳到第 4 段（回车）"
    page.click("#doneGo")
    wait_where(page, "第 4 / 6 段")
    page.keyboard.press("Enter")                                     # Q0004 confirmed; "important" still shows Q0006 (confirmed)
    wait_where(page, "第 6 / 6 段")
    page.keyboard.press("Enter")                                     # after it nothing
    title, text, button = done_texts(page)
    assert title == "「只看重点段」下没有还没确认的段了" and "全部 6 段里还剩 3 段没确认" in text
    page.keyboard.press("Enter")                                     # switches to "todo" and goes to the first open one
    wait_where(page, "第 1 / 6 段")
    assert page.input_value("#filter") == "todo"
    stored = page.evaluate(f"JSON.parse(localStorage.getItem('{KEY}_multi'))")
    assert stored["filter"] == "todo" and stored["index"] == 0                 # kept in this browser ...
    saved = wait_file(state_path, lambda s: s["state"]["answers"].get("Q0004", {}).get("confirmed"))
    assert saved["state"]["filter"] == "important" and saved["state"]["index"] == 6   # ... not in the shared file
    assert page.errors == []


def test_switching_filter_in_the_middle_goes_forward_then_wraps(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(questions=six_questions(), name="mid"))
    page = open_page(context, base + "/index.html")
    import_file(page, tmp_path, snapshot({"Q0002": rec()}))
    page.fill("#jumpTo", "3")
    page.keyboard.press("Enter")
    wait_where(page, "第 3 / 6 段")
    page.select_option("#filter", "important")                       # Q0003 is not important: the next important one after it
    wait_where(page, "第 4 / 6 段")
    page.select_option("#filter", "todo")                            # Q0004 is open: stay
    wait_where(page, "第 4 / 6 段")
    page.select_option("#filter", "all")
    page.fill("#jumpTo", "5")
    page.keyboard.press("Enter")
    wait_where(page, "第 5 / 6 段")
    page.select_option("#filter", "wrong")                           # nothing marked wrong at all: the end page, honest about it
    title, text, button = done_texts(page)
    assert title == "「只看标错的」下没有还没确认的段了" and "全部 6 段里还剩 5 段没确认" in text
    page.keyboard.press("w")                                         # keys of a question do nothing on the end page
    page.keyboard.press("z")                                         # Z still goes back (nothing marked wrong before: stays)
    assert page.is_visible("#done")
    page.select_option("#filter", "important")                       # at the end, nothing after: wraps to the first open important one
    wait_where(page, "第 4 / 6 段")
    assert page.errors == []


# ---------------------------------------------------------------- end picture: letters first, numbers small (2026-11-26)

def labels(page, canvas, count):
    """Labels the page drew on a picture (the page keeps them in data-labels): [{key, text, rect, colour}]."""
    page.wait_for_function("([id, n]) => JSON.parse(document.getElementById(id).dataset.labels || '[]').length === n", arg=[canvas, count])
    return {item["key"]: item for item in json.loads(page.get_attribute("#" + canvas, "data-labels"))}


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def click_picture(page, canvas, x, y):
    """Click a point given in picture coordinates (640 x 640) on a scaled canvas."""
    size = page.locator("#" + canvas).bounding_box()
    page.locator("#" + canvas).click(position={"x": x / 640 * size["width"], "y": y / 640 * size["height"]})


def test_end_picture_labels_are_the_letters_and_numbers_are_neutral(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="endpic"))
    page = open_page(context, base + "/index.html")
    assert page.inner_text("#endCap") == "结尾：字母是当前答案，和开头同一个字母应该是同一只鼠"
    start = labels(page, "startCanvas", 2)
    assert start["A"]["text"] == "A" and start["A"]["colour"] == "#ff9600" and start["B"]["colour"] == "#ff5a5a"
    end = labels(page, "endCanvas", 2)                                # Q0001 is pre-filled A -> 1, B -> 2
    assert end["1"]["text"] == "A 1号" and end["1"]["colour"] == "#ff9600"      # the letter's colour, not the number's (#c8a03c)
    assert end["2"]["text"] == "B 2号" and end["2"]["colour"] == "#ff5a5a"

    numbers = page.locator("#rows .opt:not(.plain)")
    assert numbers.count() == 4 and numbers.evaluate_all("o => o.map(b => b.style.color)") == ["", "", "", ""]   # no second colour set
    assert page.locator('.row:nth-child(1) .opt[data-value="2"] .holder').inner_text() == "B"                 # row A: 2 is B's now
    assert page.locator('.row:nth-child(2) .opt[data-value="1"] .holder').inner_text() == "A"
    assert page.locator(".opt.picked .holder").count() == 0
    assert page.locator('.row:nth-child(1) .opt[data-value="2"] .holder').evaluate("e => e.style.background") == "rgb(255, 90, 90)"

    page.keyboard.press("a")
    page.keyboard.press("x")                                          # A is gone: box 1 has no letter now
    end = labels(page, "endCanvas", 2)
    assert end["1"]["text"] == "1号" and end["1"]["colour"] == "#c8c8c8" and end["2"]["text"] == "B 2号"

    page.keyboard.press("a")                                          # select A, then click box 1 in the end picture
    click_picture(page, "endCanvas", 150, 150)
    assert page.locator(".row:nth-child(1) .opt.picked").get_attribute("data-value") == "1"
    assert labels(page, "endCanvas", 2)["1"]["text"] == "A 1号"
    page.keyboard.press("b")                                          # B takes 1 by clicking its label: A loses it
    rect = labels(page, "endCanvas", 2)["1"]["rect"]
    click_picture(page, "endCanvas", rect[0] + 5, rect[1] + 5)
    assert page.locator(".row:nth-child(2) .opt.picked").get_attribute("data-value") == "1"
    assert page.locator("#rows .row.empty").count() == 1
    page.wait_for_function("JSON.parse(document.getElementById('videoOverlay').dataset.labels || '[]').some(l => l.text === 'B 1号')")   # video end stage too
    assert page.errors == []


def test_labels_stay_off_other_boxes_and_labels_when_boxes_overlap(chrome, context, serve, tmp_path, build):
    q = question("Q0001", model={"A": "1", "B": "2"})
    q["boxes"] = {"in": [{"label": "A", "box": [200, 200, 120, 120]}, {"label": "B", "box": [212, 214, 120, 120]}],
                  "out": [{"label": "1", "box": [200, 200, 120, 120]}, {"label": "2", "box": [215, 212, 120, 120]}, {"label": "3", "box": [500, 0, 100, 80]}]}
    q["out"].append({"label": "3", "colour": "#3cdc3c"})
    base, _ = serve(build(questions=[q], name="overlap"))
    page = open_page(context, base + "/index.html")
    for canvas, count, boxes in (("startCanvas", 2, q["boxes"]["in"]), ("endCanvas", 3, q["boxes"]["out"])):
        shown = labels(page, canvas, count)
        own = {item["label"]: item["box"] for item in boxes}
        rects = [shown[k]["rect"] for k in own]
        for i, a in enumerate(rects):
            assert 0 <= a[0] and a[0] + a[2] <= 640 and 0 <= a[1] and a[1] + a[3] <= 640, (canvas, a)
            for b in rects[i + 1:]:
                assert overlap(a, b) == 0, (canvas, shown)                       # labels never on each other
        for k, rect in zip(own, rects):
            assert all(overlap(rect, box) == 0 for other, box in own.items() if other != k), (canvas, k, shown)   # nor on another box
            box = own[k]
            assert overlap([rect[0], rect[1] - 1, rect[2], rect[3] + 2], box) > 0, (canvas, k, shown)            # and touch their own box
    end = labels(page, "endCanvas", 3)
    assert end["3"]["text"] == "3号" and end["3"]["rect"][1] >= 0                # box at the top edge: label inside, grey, number only


def test_blind_end_picture_keeps_numbers_only(chrome, context, serve, tmp_path, build):
    base, _ = serve(build(name="blindpic", blind_ids=["Q0001", "Q0002"]))
    page = open_page(context, base + "/index.html?mode=blind")
    assert page.inner_text("#endCap") == "结尾（数字）"
    end = labels(page, "endCanvas", 2)
    assert end["1"]["text"] == "1" and end["1"]["colour"] == "#c8a03c" and end["2"]["text"] == "2" and end["2"]["colour"] == "#f0dc28"
    assert page.locator('#rows .opt[data-value="1"]').first.evaluate("b => b.style.color") == "rgb(200, 160, 60)"   # as before
    page.keyboard.press("1")                                          # A -> 1: still no letter in the picture, no holder chip
    end = labels(page, "endCanvas", 2)
    assert end["1"]["text"] == "1" and page.locator(".holder").count() == 0
    click_picture(page, "endCanvas", 350, 350)                        # clicking the picture does nothing in blind mode
    assert page.locator(".row:nth-child(2) .opt.picked").count() == 0
    assert page.errors == []


# ---------------------------------------------------------------- overview (2026-11-26)

def overview_questions():
    """Seven questions with every kind of flag mix the overview has to count; Q0006 has no model answer."""
    flags = [["high"], ["low", "tracker"], ["medium", "food"], ["high"], ["medium"], ["no_model"], ["low", "unclear"]]
    out = []
    for n, fl in enumerate(flags, start=1):
        q = question(f"Q000{n}", model=None if "no_model" in fl else {"A": "1", "B": "2"}, flags=fl)
        q["clip"] = "clips/Q0001.mp4"
        out.append(q)
    return out


OVERVIEW_ANSWERS = {
    "Q0001": rec(),                                                     # same
    "Q0002": rec(changed=True, map_={"A": "2", "B": "1"}),             # changed
    "Q0003": rec(confirmed=False, verdict="wrong"),                     # wrong
    "Q0004": rec(map_={"A": "unclear", "B": "2"}),                     # unclear
}


def page_overview(page):
    """What the overview shows: legend counts, each cell's status, and each category's numbers."""
    page.wait_for_selector("#overview", state="visible")
    legend = {el["status"]: int(el["count"]) for el in page.locator("#ovLegend .lg").evaluate_all("o => o.map(x => ({status: x.dataset.status, count: x.dataset.count}))")}
    cells = page.locator("#ovGrid .cell").evaluate_all("o => o.map(x => x.dataset.status)")
    cats = page.locator("#ovCats .cat").evaluate_all("o => o.map(x => ({key: x.dataset.key, total: Number(x.dataset.total), confirmed: Number(x.dataset.confirmed), counts: JSON.parse(x.dataset.counts)}))")
    return legend, cells, cats


def test_overview_matches_the_python_rules_and_never_saves(chrome, context, serve, tmp_path, build):
    questions = overview_questions()
    base, state_path = serve(build(questions=questions, name="ov1"))
    state.save_snapshot(state_path, snapshot(OVERVIEW_ANSWERS))
    page = open_page(context, base + "/index.html")
    assert page.is_hidden("#overview") and page.get_attribute("#overviewBtn", "aria-expanded") == "false"
    page.click("#overviewBtn")
    legend, cells, cats = page_overview(page)
    expected = state.overview(state.read_snapshot(state_path), questions)
    assert legend == expected["counts"] == {"same": 1, "changed": 1, "unclear": 1, "wrong": 1, "todo": 3}
    assert [i + 1 for i, st in enumerate(cells) if st == "wrong"] == expected["segments"]["wrong"] == [3]
    assert cells == [st for i in range(7) for st in expected["counts"] if i + 1 in expected["segments"][st]]
    assert cats == [{k: c[k] for k in ("key", "total", "confirmed", "counts")} for c in expected["categories"]]
    assert [c["key"] for c in cats] == ["important", "other", "high", "medium", "low", "unclear", "no_model", "tracker", "food"]
    assert "已确认 3 / 7" in page.inner_text("#ovSummary")
    assert "第 3 段：标错（还没改完）；" in page.get_attribute("#ovGrid .cell >> nth=2", "title")
    assert page.locator("#ovGrid .cell.here").count() == 1

    page.locator('#ovCats .cat[data-key="food"]').click()               # highlight one kind: the others are dimmed
    assert page.locator("#ovGrid .cell.dim").count() == 6
    page.locator('#ovCats .cat[data-key="food"]').click()
    assert page.locator("#ovGrid .cell.dim").count() == 0
    page.keyboard.press("v"); page.keyboard.press("v"); page.keyboard.press("Escape")   # open / close: read only
    assert page.is_hidden("#overview")
    page.wait_for_timeout(1200)                                          # longer than the page's save delay
    assert state.read_snapshot(state_path)["rev"] == 1                    # nothing was written
    assert page.errors == []


def test_overview_is_live_jumps_and_handles_a_filter_that_hides_the_question(chrome, context, serve, tmp_path, build):
    questions = overview_questions()
    base, state_path = serve(build(questions=questions, name="ov2"))
    state.save_snapshot(state_path, snapshot(OVERVIEW_ANSWERS))
    seed_local_storage(context.new_page(), base, json.dumps({"index": 4, "filter": "all", "answers": {}}))   # this browser's position
    page = open_page(context, base + "/index.html")
    wait_where(page, "第 5 / 7 段")
    page.keyboard.press("v")                                             # V opens it ...
    assert page_overview(page)[1][4] == "todo"
    page.keyboard.press("Enter")                                          # ... and the keys still work while it is open
    wait_where(page, "第 6 / 7 段")
    page.wait_for_function("document.querySelectorAll('#ovGrid .cell')[4].dataset.status === 'same'")   # live, before the file
    assert page.locator("#ovGrid .cell").nth(5).get_attribute("class").split() == ["cell", "st-todo", "here"]
    page.keyboard.press("Escape")
    assert page.is_hidden("#overview")

    page.select_option("#filter", "todo")                                 # Q0006 is open: stays
    page.click("#overviewBtn")
    page.locator("#ovGrid .cell").nth(1).click()                          # Q0002 is confirmed: hidden by "todo"
    wait_where(page, "第 2 / 7 段")                                        # exactly that one, not the next open one
    assert page.is_hidden("#overview") and page.is_visible("#jumpNote")
    assert "第 2 段不在当前筛选「只看还没确认的」里" in page.inner_text("#jumpNote .msg")
    assert page.input_value("#filter") == "todo"
    page.click("#jumpNoteAll")
    assert page.input_value("#filter") == "all" and page.is_hidden("#jumpNote")
    page.select_option("#filter", "todo")                                 # Q0002 is not open: the next open one after it
    wait_where(page, "第 3 / 7 段")
    page.click("#overviewBtn")
    page.locator("#ovGrid .cell").nth(6).click()                          # an open one: no note
    wait_where(page, "第 7 / 7 段")
    assert page.is_hidden("#jumpNote")
    page.fill("#jumpTo", "1")                                             # the jump box behaves the same
    page.keyboard.press("Enter")
    wait_where(page, "第 1 / 7 段")
    assert page.is_visible("#jumpNote")
    page.keyboard.press("Enter")                                          # moving on clears the note
    wait_where(page, "第 3 / 7 段")
    assert page.is_hidden("#jumpNote")
    assert page.errors == []


def test_overview_in_blind_mode_shows_blind_progress_only(chrome, context, serve, tmp_path, build):
    questions = overview_questions()
    page_dir = build(questions=questions, name="ov3", blind_ids=["Q0002", "Q0005", "Q0007"])
    base, state_path = serve(page_dir)
    state.save_snapshot(state_path, snapshot(OVERVIEW_ANSWERS))                                    # main progress: must not show
    blind_path = state_path.with_name("state.blind.json")
    state.save_snapshot(blind_path, snapshot({"Q0005": rec()}, key=KEY + "_blind"))
    page = open_page(context, base + "/index.html?mode=blind")
    page.keyboard.press("v")
    legend, cells, cats = page_overview(page)
    expected = state.overview(state.read_snapshot(blind_path), questions, blind_ids=["Q0002", "Q0005", "Q0007"])
    assert cells == ["todo", "same", "todo"] and legend == {k: v for k, v in expected["counts"].items() if k != "changed"}
    assert cats == [] and expected["categories"] == []
    text = page.inner_text("#overview") + " ".join(page.locator("#ovGrid .cell").evaluate_all("o => o.map(x => x.title)"))
    for leak in ("模型", "把握", "跟踪", "吃饭区", "重点", "改过"):
        assert leak not in text, leak
    assert "已确认 1 / 3" in page.inner_text("#ovSummary")
    page.locator("#ovGrid .cell").nth(2).click()
    wait_where(page, "第 3 / 3 段")
    assert page.locator("#rows .row.empty").count() == 2                  # still no pre-fill
    assert page.errors == []


def test_overview_without_the_server(chrome, context, build):
    page_dir = build(questions=overview_questions(), name="ov4")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(page_dir)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        page = open_page(context, f"http://127.0.0.1:{httpd.server_address[1]}/index.html")
        assert page.get_attribute("#saveStatus", "data-state") == "browser"
        page.keyboard.press("Enter")
        page.keyboard.press("w")
        page.click("#overviewBtn")
        legend, cells, _ = page_overview(page)
        assert cells[:3] == ["same", "wrong", "todo"] and legend["same"] == 1 and legend["wrong"] == 1 and legend["todo"] == 5
        page.locator("#ovGrid .cell").nth(5).click()
        wait_where(page, "第 6 / 7 段")
        assert page.errors == []
    finally:
        httpd.shutdown()
        httpd.server_close()
