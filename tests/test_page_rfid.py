"""The check page's "a person cannot judge it, take RFID" answer (docs/0003), in a real browser."""
from __future__ import annotations

import json

import pytest

from idgold import state
from idgold.fileio import read_js

from test_page_browser import (  # noqa: F401  (chrome, clip_dir, context, serve, build are fixtures)
    KEY, build, chrome, clip_dir, context, counts, open_page, serve, wait_file, wait_where,
)
from test_page_multi import many, settled

pytestmark = pytest.mark.browser

EVIDENCE = {"seconds": 20, "rule": "direct", "questions": {
    "Q0002": {"in": {"A": {"tag": "T01", "dt": -5.3}, "B": None}, "out": {"1": {"tag": "T01", "dt": 3.6}, "2": {"tag": "T02", "dt": 2.0}},
              "answer": {"A": "1", "B": "unclear"}}}}


def with_evidence(page_dir):
    (page_dir / "rfid.js").write_text("window.GOLD_RFID = " + json.dumps(EVIDENCE) + ";\n", encoding="utf-8")
    return page_dir


def test_the_rfid_answer_shows_its_evidence_saves_with_the_name_and_counts_as_answered(context, serve, build):
    base, state_path = serve(with_evidence(build(questions=many(4), name="rfid")))
    page = open_page(context, base + "/index.html")
    assert page.is_visible("#rfidBox") and page.is_disabled("#rfidUse")                 # Q0001 has no reads
    assert "没有读数" in page.inner_text("#rfidEvidence")
    page.keyboard.press("ArrowRight"); wait_where(page, "第 2 / 4 段")
    text = page.inner_text("#rfidEvidence")
    assert "字母 A T01（题结束前 5.3 秒）；B 没有读数" in text and "推出：A→1号，B→定不了" in text
    page.click("#rfidUse")                                                              # moves on, like a confirmation
    wait_where(page, "第 3 / 4 段")
    saved = wait_file(state_path, lambda s: "Q0002" in s["state"]["answers"])["state"]["answers"]["Q0002"]
    assert saved["verdict"] == "rfid" and saved["confirmed"] is False and saved["map"] == {"A": "1", "B": "unclear"} and saved["by"] == "测试员"
    assert "按 RFID 1" in page.inner_text("#progress") and counts(page) == (0, 0, 0)        # not a confirmation, not wrong
    page.keyboard.press("v")
    cells = page.locator("#ovGrid .cell").evaluate_all("o => o.map(x => x.dataset.status)")
    assert cells[1] == "rfid" and "按 RFID（人判断不了）" in page.inner_text("#ovLegend")
    expected = state.overview(state.read_snapshot(state_path), read_js(state_path.parent.parent / "rfid" / "data.js")["questions"])
    assert expected["counts"]["rfid"] == 1
    page.keyboard.press("Escape")
    page.select_option("#filter", "todo")                                               # answered from RFID: not "still to do"
    page.fill("#jumpTo", "1"); page.keyboard.press("Enter"); wait_where(page, "第 1 / 4 段")
    page.keyboard.press("ArrowRight"); wait_where(page, "第 3 / 4 段")
    page.fill("#jumpTo", "2"); page.keyboard.press("Enter"); wait_where(page, "第 2 / 4 段")
    assert "按 RFID（人判断不了）" in page.inner_text("#fileNote")
    page.click('.row:nth-child(1) .opt[data-value="2"]')                                # a person judges it after all
    after = wait_file(state_path, lambda s: s["state"]["answers"]["Q0002"].get("verdict") != "rfid")["state"]["answers"]["Q0002"]
    assert after["confirmed"] is False and "verdict" not in after and after["v"] == 2
    assert page.errors == []


def test_without_an_evidence_file_or_in_blind_mode_there_is_no_rfid_answer(context, serve, build, tmp_path):
    base, _ = serve(build(questions=many(3), name="norfid"))
    page = open_page(context, base + "/index.html")
    assert page.is_hidden("#rfidBox")
    base2, _ = serve(with_evidence(build(questions=many(3), name="blindrfid", blind_ids=["Q0002"])), tmp_path / "work2" / "state.json")
    blind = open_page(context, base2 + "/index.html?mode=blind")
    settled(blind)
    assert blind.is_hidden("#rfidBox") and blind.evaluate("window.GOLD_RFID === undefined")
    assert page.errors == [] and blind.errors == []
