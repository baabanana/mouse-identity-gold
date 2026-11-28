#!/usr/bin/env python3
"""Check that the check page imports a progress snapshot and that the server file gets the same counts.

    uv run python scripts/check_page_import.py --page <page dir> --snapshot <check_state_*.json or export file>

Starts `idgold server` (a subprocess, free port, fresh temporary state file), opens the page in headless Chrome
(playwright, the locally installed Google Chrome: nothing is downloaded), imports the snapshot through the page's
"导入进度" button, reads the header counts, waits until the page reports the save and reads the state file.
Prints JSON {confirmed, wrong, changed, saved_to_file, ...} and exits 0 only when the page counts equal the counts
expected from the snapshot (records of the page's questions that are confirmed or marked wrong) and the file has the same.
Exit codes: 0 ok, 1 counts differ or nothing was saved, 2 could not run (server, Chrome, page error).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run from a checkout without installing the package

from idgold import state  # noqa: E402

HEADER = re.compile(r"已确认 (\d+)，标错 (\d+)，改过 (\d+)")


def expected_counts(page: Path, snapshot: Path) -> dict[str, int]:
    """What the page should show after importing `snapshot`: confirmed / wrong / changed of the page's own questions."""
    ids = set(state.page_question_ids(page))
    incoming = state.normalize(state.load_any(snapshot))
    incoming["state"]["answers"] = {qid: rec for qid, rec in incoming["state"]["answers"].items() if qid in ids}
    counts = state.summary(incoming)
    return {key: counts[key] for key in ("confirmed", "wrong", "changed")}


def start_server(page: Path, state_path: Path, log: Path) -> tuple[subprocess.Popen, str]:
    handle = log.open("w")
    process = subprocess.Popen(
        [sys.executable, "-m", "idgold.server", "--page", str(page), "--state", str(state_path), "--port", "0"],
        stdout=handle, stderr=subprocess.STDOUT, text=True, cwd=ROOT,
    )
    deadline = time.time() + 20
    while time.time() < deadline:
        match = re.search(r"listening on (http://\S+?)/", log.read_text(encoding="utf-8"))
        if match:
            return process, match.group(1)
        if process.poll() is not None:
            raise RuntimeError("idgold server exited: " + log.read_text(encoding="utf-8").strip())
        time.sleep(0.1)
    process.terminate()
    raise RuntimeError("idgold server did not start: " + log.read_text(encoding="utf-8").strip())


def run(page_dir: Path, snapshot: Path, timeout: float, screenshot: Path | None) -> dict:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError("playwright is not installed: uv sync --group browser") from error

    expected = expected_counts(page_dir, snapshot)
    with tempfile.TemporaryDirectory(prefix="idgold-check-") as tmp:
        tmp_path = Path(tmp)
        state_path = tmp_path / "state.json"
        process, base = start_server(page_dir, state_path, tmp_path / "server.log")
        try:
            with sync_playwright() as p:
                try:
                    browser = p.chromium.launch(channel="chrome", headless=True)
                except Exception as error:
                    raise RuntimeError(f"Google Chrome is not available to playwright: {str(error).splitlines()[0]}") from error
                try:
                    context = browser.new_context()
                    context.set_default_timeout(timeout * 1000)
                    page = context.new_page()
                    errors: list[str] = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto(base + "/index.html")
                    page.wait_for_function("document.getElementById('saveStatus').dataset.state !== 'loading' && document.getElementById('progress').textContent.includes('已确认')")
                    if page.get_attribute("#saveStatus", "data-state") != "server":
                        raise RuntimeError("the page did not find the server: " + page.inner_text("#saveStatus"))
                    page.set_input_files("#importFile", str(snapshot))
                    page.wait_for_function("!document.getElementById('notice').hidden")
                    notice = page.inner_text("#notice .msg")
                    if page.get_attribute("#notice", "data-kind") == "error":
                        raise RuntimeError("the page refused the import: " + notice)
                    match = HEADER.search(page.inner_text("#progress"))
                    if not match:
                        raise RuntimeError("no counts in the page header: " + page.inner_text("#progress"))
                    shown = dict(zip(("confirmed", "wrong", "changed"), map(int, match.groups())))
                    saved = False
                    try:
                        page.wait_for_function("(() => { const el = document.getElementById('saveStatus'); return el.dataset.state === 'server' && Number(el.dataset.rev) >= 1; })()")
                        saved = True
                    except Exception:
                        pass
                    if screenshot:
                        page.screenshot(path=str(screenshot))
                    if errors:
                        raise RuntimeError("page errors: " + "; ".join(errors))
                finally:
                    browser.close()
            in_file: dict[str, int] | None = None
            if state_path.exists():
                counts = state.summary(state.read_snapshot(state_path))
                in_file = {key: counts[key] for key in ("confirmed", "wrong", "changed")}
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    saved_to_file = bool(saved and in_file is not None and in_file == shown)
    return {**shown, "saved_to_file": saved_to_file, "expected": expected, "in_file": in_file, "import_message": notice}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", type=Path, required=True, help="page directory (index.html, data.js, frames.js, clips/)")
    parser.add_argument("--snapshot", type=Path, required=True, help="old browser snapshot ({key, savedAt, state}) or an export file")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for each page step")
    parser.add_argument("--screenshot", type=Path, help="save a screenshot of the page after the import")
    args = parser.parse_args(argv)
    try:
        result = run(args.page, args.snapshot, args.timeout, args.screenshot)
    except Exception as error:  # noqa: BLE001 - report and exit non-zero
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    ok = result["saved_to_file"] and {k: result[k] for k in ("confirmed", "wrong", "changed")} == result["expected"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
