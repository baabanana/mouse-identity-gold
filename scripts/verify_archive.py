#!/usr/bin/env python3
"""Re-run every step on archived inputs and compare item by item with the archived results.

The archive is not part of this repository. Point the script at it:

    uv run python scripts/verify_archive.py \
        --archive <analysis repo>/experiments \
        --local   <copy of the files that were never committed>/experiments \
        --record  <record directory> --hour 2026-11-03_21h --exclude-tags <mis-registered card> \
        --work    <new work directory> [--render <existing render dir>] [--page-check]

Archive layout used (experiment ids of the internal record):
  H007_full_clips/{questions_key.json, data.js, metrics.json}   questions, clip list, counts
  H008_model/task.json, H008_model_run/{raw_results.jsonl, model_answers.json, summary.json}
  H009_check/, H011_check/, H012_check/, H014_check/, H015_check/  data.js of each page version
  H011_boxes/boxes.json, H013_review/{scenes.json, verify_all.json}
  annotations/{check_state_2026-11-09.json, merged_answers_2026-11-09.json}
  local: H007_full_clips/clips/*.mp4, H012_frames/frames.js
Expected segmentation counts come from the archive's registry (E012), which has no machine-readable output.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idgold import cli, frames, merge, page, questions, scenes, segments  # noqa: E402
from idgold.fileio import read_js, read_json, write_json  # noqa: E402

EXPECTED_SEGMENTS = {
    "segments": 1181,
    "events": 754,
    "events_by_kind": {"appear": 132, "contact": 369, "disappear": 143, "gap": 110},
    "anchor_tags": 19,
    "segments_with_two_tags": 1,
    "rows_accounted": True,
}
EXPECTED_HUMAN = {"confirmed": 104, "wrong": 1, "changed": 40}

ROWS: list[dict] = []


def check(item: str, ok: bool, detail: str = "") -> bool:
    ROWS.append({"item": item, "ok": bool(ok), "detail": detail})
    print(f"[{'OK ' if ok else 'DIFF'}] {item}  {detail}", flush=True)
    return ok


def json_diff(new, old, limit: int = 5) -> str:
    if isinstance(new, dict) and isinstance(old, dict):
        keys = [k for k in sorted(set(new) | set(old), key=str) if new.get(k) != old.get(k)]
        return f"{len(keys)} keys differ: {keys[:limit]}" if keys else ""
    if isinstance(new, list) and isinstance(old, list):
        idx = [i for i, (a, b) in enumerate(zip(new, old)) if a != b]
        return f"len {len(new)} vs {len(old)}; {len(idx)} items differ: {idx[:limit]}"
    return "values differ"


def compare(item: str, new, old) -> bool:
    return check(item, new == old, "" if new == old else json_diff(new, old))


def decode(path: Path):
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        out.append(image.astype(np.float32))
    return out


def compare_clips(new_dir: Path, old_dir: Path, ids: list[str], every: int) -> None:
    import numpy as np

    counts_equal, psnrs, strong = 0, [], []
    sampled = ids[::every]
    for qid in ids:
        a, b = new_dir / f"{qid}.mp4", old_dir / f"{qid}.mp4"
        if qid not in sampled:
            continue
        fa, fb = decode(a), decode(b)
        counts_equal += len(fa) == len(fb)
        for x, y in zip(fa, fb):
            mse = float(np.mean((x - y) ** 2))
            psnrs.append(99.0 if mse == 0 else 10 * np.log10(255**2 / mse))
            strong.append(float(np.mean(np.abs(x - y).max(axis=2) > 64)))
    check(f"clips: decoded frame count equal ({len(sampled)} clips)", counts_equal == len(sampled), f"{counts_equal}/{len(sampled)}")
    detail = f"PSNR min {min(psnrs):.1f} dB, median {np.median(psnrs):.1f} dB; pixels off by > 64: max {100 * max(strong):.3f}% of a frame"
    check("clips: pixels close (not bytes: encoder and OpenCV versions differ)", min(psnrs) >= 30.0, detail)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--hour", required=True)
    parser.add_argument("--frames", type=int, default=18000)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--exclude-tags", default=None)
    parser.add_argument("--work", type=Path, required=True, help="new directory for the re-run outputs")
    parser.add_argument("--render", type=Path, help="an `idgold render` output of the same window to compare (rendering is slow; run it separately)")
    parser.add_argument("--clip-every", type=int, default=1, help="compare every n-th clip's pixels (default all)")
    parser.add_argument("--page-check", action="store_true", help="also import the human snapshot into the new page in headless Chrome")
    args = parser.parse_args()
    A, L, W = args.archive, args.local, args.work
    W.mkdir(parents=True, exist_ok=False)

    # 1. segments (E012)
    segments.run(Namespace(record=args.record, hour=args.hour, frames=args.frames, skip_frames=0, session=None, margin=8.0, margins=[], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=-0.2, tags=None, exclude_tags=args.exclude_tags, no_anchors=False, out=W / "segments"))
    summary = read_json(W / "segments" / "summary.json")
    for key, value in EXPECTED_SEGMENTS.items():
        check(f"E012 segments: {key}", summary[key] == value, f"{summary[key]} (archive {value})")

    # 2. questions (H007)
    questions.run(Namespace(segments=W / "segments", seed=args.seed, slice=150, pad=30, label_frames=20, episode_gap=5, out=W / "questions"))
    key_new, key_old = read_json(W / "questions" / "questions_key.json"), read_json(A / "H007_full_clips" / "questions_key.json")
    compare("H007 questions_key.json: meta", key_new["meta"], key_old["meta"])
    compare(f"H007 questions_key.json: {len(key_old['questions'])} questions, every field", key_new["questions"], key_old["questions"])
    metrics_old, q_summary = read_json(A / "H007_full_clips" / "metrics.json"), read_json(W / "questions" / "summary.json")
    for field in ("questions", "by_kind", "skipped", "in_out_sizes", "max_group"):
        compare(f"H007 metrics.json: {field}", q_summary[field], metrics_old[field])

    # 3. scenes, boxes, per-frame boxes (H013 scenes, H011, H012)
    scenes.run(Namespace(record=args.record, segments=W / "segments", questions=W / "questions", region_groups=None, out=W / "scenes"))
    compare("scenes.json (region / feeding area per question)", read_json(W / "scenes" / "scenes.json"), read_json(A / "H013_review" / "scenes.json"))
    frames.run(Namespace(segments=W / "segments", questions=W / "questions", size=640, frame_size=1024, out=W / "frames"))
    compare("H011 boxes.json (stills)", read_json(W / "frames" / "boxes.json"), read_json(A / "H011_boxes" / "boxes.json"))
    compare("H012 frames.js (JSON)", read_js(W / "frames" / "frames.js"), read_js(L / "H012_frames" / "frames.js"))
    check("H012 frames.js (bytes)", (W / "frames" / "frames.js").read_bytes() == (L / "H012_frames" / "frames.js").read_bytes())

    # 4. first-pass answers re-parsed offline from the saved batch results (H008); no API call
    parsed = W / "llm_parse_raw"
    cli.main(["llm", "parse-raw", "--task", str(A / "H008_model" / "task.json"), "--raw", str(A / "H008_model_run" / "raw_results.jsonl"), "--model", "claude-opus-5-5", "--out", str(parsed)])
    compare("H008 model_answers.json", read_json(parsed / "model_answers.json"), read_json(A / "H008_model_run" / "model_answers.json"))
    compare("H008 summary.json (tokens, cost, failures)", read_json(parsed / "summary.json"), read_json(A / "H008_model_run" / "summary.json"))
    model = read_json(parsed / "model_answers.json")

    # 5. clips (H007) and grid task list (H008)
    if args.render:
        data_new, data_old = read_js(args.render / "data.js"), read_js(A / "H007_full_clips" / "data.js")
        compare("H007 data.js (clip list, lengths, labels, colours)", data_new, data_old)
        rmetrics = read_json(args.render / "metrics.json")
        check("render: all clips, video sha256 vs manifest", rmetrics["rendered"] == len(key_old["questions"]) and rmetrics["video_mismatch"] == 0 and not rmetrics["errors"], f"rendered {rmetrics['rendered']}, videos checked {rmetrics['videos_checked']}, mismatch {rmetrics['video_mismatch']}")
        compare_clips(args.render / "clips", L / "H007_full_clips" / "clips", [q["id"] for q in key_old["questions"]], args.clip_every)
        cli.main(["sheets", "--clips", str(args.render), "--out", str(W / "sheets"), "--no-images"])
        compare("H008 task.json (grid frames per question)", read_json(W / "sheets" / "task.json"), read_json(A / "H008_model" / "task.json"))
        clips_data = data_new
    else:
        check("H007 clips: not compared (no --render given)", True, "skipped")
        clips_data = read_js(A / "H007_full_clips" / "data.js")

    # 6. page data of every page version, rebuilt from the re-run outputs
    boxes, scene_map = read_json(W / "frames" / "boxes.json"), read_json(W / "scenes" / "scenes.json")
    verified = read_json(A / "H013_review" / "verify_all.json")
    compare("H009 page data.js", page.build_data(clips_data, key_new, model), read_js(A / "H009_check" / "data.js"))
    compare("H011 page data.js", page.build_data(clips_data, key_new, model, boxes), read_js(A / "H011_check" / "data.js"))
    compare("H012 page data.js", page.build_data(clips_data, key_new, model, boxes), read_js(A / "H012_check" / "data.js"))
    compare("H014 page data.js (old review read in)", page.build_data(clips_data, key_new, model, boxes, scene_map, verified, still_unsure=False), read_js(A / "H014_check" / "data.js"))
    h15 = page.build_data(clips_data, key_new, model, boxes, scene_map, verified)
    compare("H015 page data.js", h15, read_js(A / "H015_check" / "data.js"))

    # 7. merge with the human snapshot
    state = read_json(A / "annotations" / "check_state_2026-11-09.json")
    merge.check_meta(state, h15["meta"])
    merged = merge.merge(h15, merge.progress_answers(state))
    compare("merged_answers_2026-11-09.json", merged, read_json(A / "annotations" / "merged_answers_2026-11-09.json"))
    write_json(W / "gold_2026-11-09.json", merged, indent=0)
    answers = state["state"]["answers"]
    counts = {"confirmed": sum(bool(r.get("confirmed")) for r in answers.values()), "wrong": sum(r.get("verdict") == "wrong" and not r.get("confirmed") for r in answers.values()), "changed": sum(bool(r.get("confirmed") and r.get("changed")) for r in answers.values())}
    compare("snapshot counts (file)", counts, EXPECTED_HUMAN)

    # 8. the new check page imports the snapshot (headless Chrome)
    if args.page_check:
        render_dir = args.render or None
        if render_dir is None:
            check("page import: needs --render", False, "skipped")
        else:
            page.run(Namespace(render=render_dir, questions=W / "questions", frames=W / "frames", scenes=W / "scenes", model=parsed / "model_answers.json", legacy_review=A / "H013_review" / "verify_all.json", copy_clips=False, out=W / "page_legacy"))
            compare("page_legacy data.js == H015 page data", read_js(W / "page_legacy" / "data.js"), read_js(A / "H015_check" / "data.js"))
            out = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_page_import.py"), "--page", str(W / "page_legacy"), "--snapshot", str(A / "annotations" / "check_state_2026-11-09.json")], capture_output=True, text=True)
            try:
                shown = json.loads(out.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                shown = {"error": (out.stdout + out.stderr)[-500:]}
            check("page import of the 2026-11-09 snapshot (headless Chrome)", out.returncode == 0 and all(shown.get(k) == v for k, v in EXPECTED_HUMAN.items()) and shown.get("saved_to_file") is True, json.dumps(shown, ensure_ascii=False))

    write_json(W / "verify_report.json", ROWS, indent=1)
    bad = [r for r in ROWS if not r["ok"]]
    print(f"\n{len(ROWS) - len(bad)}/{len(ROWS)} items equal", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
