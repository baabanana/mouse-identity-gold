"""Sample package builder / verifier and the chain review page (no video decoding here)."""
import hashlib
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

import synth
from conftest import HOUR
from idgold import chain_review

ROOT = Path(__file__).resolve().parents[1]
CC_BY = "Attribution 4.0 International\n\n(test copy of the license text)\n"


def fake_videos(record: Path) -> None:
    """Replace the manifest's videos by small files with matching sha256 (the builder copies bytes only)."""
    manifest = pd.read_csv(record / "manifest.csv")
    digests = []
    for name in manifest["video"]:
        data = f"not a real video {name}".encode()
        (record / HOUR / "video" / name).write_bytes(data)
        digests.append(hashlib.sha256(data).hexdigest())
    manifest["video_sha256"] = digests
    manifest["first_frame_id"] = [1000, 1150]
    manifest["last_frame_id"] = [1149, 1299]
    manifest["frames"] = 150
    manifest.to_csv(record / "manifest.csv", index=False)
    rfid = pd.read_csv(record / HOUR / "rfid.csv", dtype=str, keep_default_na=False)
    rfid["reader"] = [f"Box7:r{i % 12 + 1:02d}c03" for i in range(len(rfid))]  # realistic reader names (device prefix)
    rfid["number"] = "900000000000123"
    rfid.to_csv(record / HOUR / "rfid.csv", index=False)


def build(tmp_path: Path, record: Path, gold: Path | None = None) -> Path:
    lic = tmp_path / "cc.txt"
    lic.write_text(CC_BY, encoding="utf-8")
    out = tmp_path / "pkg"
    cmd = [sys.executable, str(ROOT / "scripts" / "make_sample_release.py"), "--record", str(record), "--hour", HOUR, "--chunks", "7-8",
           "--name", "sample-test", "--site", "siteZ", "--seed", "3", "--exclude-tags", "T99", "--license-file", str(lic),
           "--tag-map-out", str(tmp_path / "private_map.json"), "--out", str(out)]
    if gold:
        cmd += ["--gold-answers", str(gold)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def test_sample_package_is_pseudonymised_and_verifiable(tmp_path):
    record = synth.make_record(tmp_path, video=False, hour=HOUR)
    fake_videos(record)
    gold = tmp_path / "answers.json"
    gold.write_text(json.dumps({"Q0001": {"A": "1", "B": "2"}}), encoding="utf-8")
    out = build(tmp_path, record, gold)
    mapping = json.loads((tmp_path / "private_map.json").read_text())["mapping"]
    ok = subprocess.run([sys.executable, str(out / "verify_release.py"), str(out), "--extract-to", str(tmp_path / "x")], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout
    base = tmp_path / "x" / "sample-test"
    rec = json.loads((base / "records/rec1/record.json").read_text())
    assert rec["site"] == "siteZ" and "host" not in rec and all(m["card_id"].startswith("T") for m in rec["mice"])
    rfid = pd.read_csv(base / f"records/rec1/{HOUR}/rfid.csv", dtype=str, keep_default_na=False)
    assert set(rfid["tag"]) <= set(mapping.values()) and (rfid["number"] == "").all() and not rfid["reader"].str.contains(":").any()
    tracks = pd.read_csv(base / f"records/rec1/{HOUR}/tracks.csv", dtype=str, keep_default_na=False)
    assert set(tracks["mouse_id"]) <= set(mapping.values()) | {"unknown"}
    assert sorted(p.name for p in (base / f"records/rec1/{HOUR}/video").iterdir()) == ["raw_000007.mp4", "raw_000008.mp4"]
    expected = base / "expected"
    assert json.loads((expected / "run.json").read_text())["exclude_tags"] == mapping["T99"]
    assert (expected / "metrics.json").exists() and (expected / "questions_key.json").exists()
    # T06 and T99 are real tags whose pseudonyms differ (T04, T05): they and the device prefix never reach the package
    assert mapping["T06"] == "T04" and mapping["T99"] == "T05"
    for p in base.rglob("*"):
        if p.is_file() and p.suffix in (".csv", ".json", ".md"):
            text = p.read_text(encoding="utf-8")
            assert "T06" not in text and "T99" not in text and "Box7" not in text and "900000000000123" not in text, p


def test_sample_package_is_reproducible_and_tamper_evident(tmp_path):
    record = synth.make_record(tmp_path, video=False, hour=HOUR)
    fake_videos(record)
    a = build(tmp_path / "a", record) if (tmp_path / "a").mkdir() is None else None
    b = build(tmp_path / "b", record) if (tmp_path / "b").mkdir() is None else None
    assert (a / "sample-test.tar").read_bytes() == (b / "sample-test.tar").read_bytes()
    with open(a / "sample-test.tar", "r+b") as handle:
        handle.seek(2000)
        handle.write(b"X")
    bad = subprocess.run([sys.executable, str(a / "verify_release.py"), str(a)], capture_output=True, text=True)
    assert bad.returncode == 1 and "sha256 differs" in bad.stdout


def test_builder_refuses_private_map_inside_package(tmp_path):
    record = synth.make_record(tmp_path, video=False, hour=HOUR)
    lic = tmp_path / "cc.txt"
    lic.write_text(CC_BY, encoding="utf-8")
    out = tmp_path / "pkg"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_release.py"), "--record", str(record), "--hour", HOUR, "--chunks", "7-8", "--name", "s",
                           "--site", "siteZ", "--license-file", str(lic), "--tag-map-out", str(out / "map.json"), "--out", str(out)], capture_output=True, text=True)
    assert proc.returncode != 0 and not out.exists()


def test_chain_review_page_without_clips(tmp_path, work, record):
    chain = tmp_path / "chain"
    chain.mkdir()
    (chain / "summary.json").write_text(json.dumps({"same_tag_overlaps": [{"tag": "T01", "chains": ["C1", "C2"], "n_frames": 20, "first": 1150, "last": 1169}]}))
    (chain / "chains.json").write_text(json.dumps({"chains": [
        {"id": "C1", "tag": "T01", "status": "tagged", "anchors": {"T01": 1}, "tracks": [{"track": 1, "spans": [[1000, 1199]]}], "first_frame": 1000, "last_frame": 1199, "nodes": ["Q0001:out:1"]},
        {"id": "C2", "tag": "T01", "status": "tagged", "anchors": {"T01": 1}, "tracks": [{"track": 2, "spans": [[1150, 1169]]}], "first_frame": 1150, "last_frame": 1169, "nodes": ["Q0001:out:2"]},
    ]}))
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"meta": {}, "answers": {"Q0001": {"map": {"A": "1"}, "source": "human", "still_unsure": False}}}))
    out = tmp_path / "review"
    chain_review.run(Namespace(chain=chain, segments=work / "segments", questions=work / "questions", gold=gold, record=record, pad_seconds=1.0, no_render=True, out=out))
    cases = json.loads((out / "overlaps.json").read_text())
    assert len(cases) == 1
    case = cases[0]
    assert (case["clip_lo"], case["clip_hi"]) == (1120, 1199)
    assert case["sides"]["A"]["anchors"][0]["track"] == 1  # the T01 read next to track 1 at second 0 lies in C1's span
    assert case["sides"]["A"]["items"][0]["source"] == "human" and case["sides"]["B"]["items"][0]["label"] == "2"
    page = (out / "index.html").read_text()
    assert "同一张卡" in page and "__DATA__" not in page and '"tag": "T01"' in page
    with pytest.raises(FileExistsError):
        chain_review.run(Namespace(chain=chain, segments=work / "segments", questions=work / "questions", gold=gold, record=record, pad_seconds=1.0, no_render=True, out=out))


def test_chain_review_renders_a_clip(tmp_path):
    from conftest import have_ffmpeg
    if not have_ffmpeg():
        pytest.skip("ffmpeg not installed")
    import cv2
    from idgold import questions, segments

    record = synth.make_record(tmp_path, video=True, hour=HOUR)
    w = tmp_path / "work"
    segments.run(Namespace(record=record, hour=HOUR, frames=300, skip_frames=0, session=None, margin=8.0, margins=[], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=0.0, tags=None, exclude_tags=None, no_anchors=False, out=w / "segments"))
    questions.run(Namespace(segments=w / "segments", seed=1, slice=150, pad=30, label_frames=20, episode_gap=5, out=w / "questions"))
    chain = tmp_path / "chain"
    chain.mkdir()
    (chain / "summary.json").write_text(json.dumps({"same_tag_overlaps": [{"tag": "T01", "chains": ["C1", "C2"], "n_frames": 20, "first": 1150, "last": 1169}]}))
    (chain / "chains.json").write_text(json.dumps({"chains": [
        {"id": "C1", "tag": "T01", "status": "tagged", "anchors": {"T01": 1}, "tracks": [{"track": 1, "spans": [[1000, 1199]]}], "first_frame": 1000, "last_frame": 1199, "nodes": []},
        {"id": "C2", "tag": "T01", "status": "tagged", "anchors": {}, "tracks": [{"track": 2, "spans": [[1150, 1169]]}], "first_frame": 1150, "last_frame": 1169, "nodes": []},
    ]}))
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"meta": {}, "answers": {}}))
    out = tmp_path / "review"
    chain_review.run(Namespace(chain=chain, segments=w / "segments", questions=w / "questions", gold=gold, record=record, pad_seconds=1.0, no_render=False, out=out))
    case = json.loads((out / "overlaps.json").read_text())[0]
    clip = cv2.VideoCapture(str(out / case["clip"]))
    assert int(clip.get(cv2.CAP_PROP_FRAME_COUNT)) == case["rendered_frames"] == case["clip_hi"] - case["clip_lo"] + 1
    assert (clip.get(cv2.CAP_PROP_FRAME_WIDTH), clip.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (640, 640)
