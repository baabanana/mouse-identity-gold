#!/usr/bin/env python3
"""Build the sample data package: a short window of one record, pseudonymised, plus expected pipeline outputs.

    uv run python scripts/make_sample_release.py --record <record dir> --hour 2026-11-03_21h --chunks 4504-4505 \
        --name mouse-identity-gold-sample-v1 --record-name rec1 --site siteE --seed 9 \
        --license-file <CC BY 4.0 text> --tag-map-out <private file> --out <staging dir>/mouse-identity-gold-sample-v1 \
        [--gold-answers <human answers {qid: {letter: answer}} for the sample's questions>] [--expected-questions <questions_key.json>]

What changes on the way into the package:
- tags (RFID card ids) -> T01, T02, ... in sorted order (tags read but not on the roster -> U01, ...); the mapping is
  written only to --tag-map-out, which must be outside the package; printed tag numbers are blanked;
- reader names keep only their row / column (rXXcYY); record.json keeps only what the tools read (mouse list,
  coordinate space, time-zone offset, light schedule, units, keypoints) and the public site code;
- video files are copied byte for byte and renamed raw_<chunk>.mp4 (no wall-clock time in the name);
- visual_tracks / tracks / frames / rfid keep only the window's rows.
The package (tar with sorted members, fixed mtime and owner) is byte-identical for the same inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from idgold import frames as frames_step, metrics as metrics_step, questions as questions_step, scenes as scenes_step, segments as segments_step  # noqa: E402
from idgold.fileio import read_json  # noqa: E402

MTIME = 1_767_225_600  # 2026-01-01T00:00:00Z, fixed for reproducible tars


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tag_mapping(roster: list[str], read_tags: set[str]) -> dict[str, str]:
    mapping = {tag: f"T{i:02d}" for i, tag in enumerate(sorted(roster), start=1)}
    for i, tag in enumerate(sorted(read_tags - set(mapping)), start=1):
        mapping[tag] = f"U{i:02d}"
    return mapping


def build_tree(args: argparse.Namespace, tree: Path) -> dict:
    src = Path(args.record)
    record = json.loads((src / "record.json").read_text(encoding="utf-8"))
    first_chunk, last_chunk = (int(x) for x in args.chunks.split("-"))
    chunks = set(range(first_chunk, last_chunk + 1))
    hour_src = src / args.hour
    frames = pd.read_csv(hour_src / "frames.csv")
    frames = frames[frames["chunk_index"].isin(chunks)].sort_values("time")
    f0, f1, t0, t1 = int(frames["frame_id"].min()), int(frames["frame_id"].max()), float(frames["time"].min()), float(frames["time"].max())
    rfid = pd.read_csv(hour_src / "rfid.csv", dtype=str, keep_default_na=False)
    rfid = rfid[(rfid["time"].astype(float) >= t0 - 1) & (rfid["time"].astype(float) <= t1 + 1)].copy()
    roster = [str(m["card_id"]) for m in record.get("mice", []) if m.get("card_id")]
    mapping = tag_mapping(roster, set(rfid["tag"]) - {""})

    dst = tree / "records" / args.record_name
    hour_dst = dst / args.hour
    (hour_dst / "video").mkdir(parents=True)
    (dst / "arena").mkdir()
    public = {
        "record_id": args.record_name,
        "site": args.site,
        "format_version": record.get("format_version"),
        "coordinate_space": record.get("coordinate_space"),
        "timezone": {"utc_offset": record.get("timezone", {}).get("utc_offset")},
        "light": {k: v for k, v in (record.get("light") or {}).items() if k in ("lights_on", "lights_off")},
        "units": record.get("units"),
        "keypoints": record.get("keypoints"),
        "skeleton": record.get("skeleton"),
        "mice": [{"alias": f"M{mapping[str(m['card_id'])][1:]}", "card_id": mapping[str(m["card_id"])]} for m in sorted(record.get("mice", []), key=lambda m: mapping[str(m["card_id"])])],
        "note": "sample package: card ids pseudonymised (T01...), only the fields the tools read are kept",
    }
    (dst / "record.json").write_text(json.dumps(public, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    regions = json.loads((src / "arena" / "regions.json").read_text(encoding="utf-8"))
    for region in regions["content"]["regions"]:
        region.pop("id", None)
        region.pop("description", None)
    (dst / "arena" / "regions.json").write_text(json.dumps(regions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    manifest = pd.read_csv(src / "manifest.csv")
    manifest = manifest[manifest["chunk_index"].isin(chunks) & manifest["video"].notna()].drop_duplicates("chunk_index", keep="last")
    rows = []
    for entry in manifest.sort_values("chunk_index").itertuples(index=False):
        name = f"raw_{int(entry.chunk_index):06d}.mp4"
        shutil.copyfile(hour_src / "video" / entry.video, hour_dst / "video" / name)
        if sha256(hour_dst / "video" / name) != entry.video_sha256:
            raise SystemExit(f"sha256 mismatch for chunk {entry.chunk_index}")
        rows.append({"chunk_index": int(entry.chunk_index), "hour": args.hour, "first_frame_id": int(entry.first_frame_id), "last_frame_id": int(entry.last_frame_id), "frames": int(entry.frames), "video": name, "video_sha256": entry.video_sha256})
    pd.DataFrame(rows).to_csv(dst / "manifest.csv", index=False)

    frames.to_csv(hour_dst / "frames.csv", index=False)
    visual = pd.read_csv(hour_src / "visual_tracks.csv")
    visual[(visual["frame_id"] >= f0) & (visual["frame_id"] <= f1)].to_csv(hour_dst / "visual_tracks.csv", index=False)
    tracks = pd.read_csv(hour_src / "tracks.csv", dtype={"mouse_id": str, "mouse": str}, keep_default_na=False)
    tracks = tracks[(tracks["frame_id"].astype(int) >= f0) & (tracks["frame_id"].astype(int) <= f1)].copy()
    tracks["mouse_id"] = tracks["mouse_id"].map(lambda t: mapping.get(t, t))
    tracks["mouse"] = tracks["mouse_id"].map(lambda t: f"M{t[1:]}" if t in mapping.values() else t)
    tracks.to_csv(hour_dst / "tracks.csv", index=False)
    rfid["tag"] = rfid["tag"].map(lambda t: mapping.get(t, t))
    if "number" in rfid:
        rfid["number"] = ""
    rfid["reader"] = rfid["reader"].map(lambda r: r.split(":")[-1])
    rfid.to_csv(hour_dst / "rfid.csv", index=False)
    return {"f0": f0, "f1": f1, "chunks": sorted(chunks), "mapping": mapping, "roster": len(roster)}


def expected_outputs(args: argparse.Namespace, tree: Path, info: dict, work: Path) -> dict:
    record = tree / "records" / args.record_name
    exclude = ",".join(info["mapping"][t] for t in (args.exclude_tags or "").split(",") if t)
    segments_step.run(Namespace(record=record, hour=args.hour, frames=info["f1"] - info["f0"] + 1, skip_frames=0, session=None, margin=8.0, margins=[], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=-0.2, tags=None, exclude_tags=exclude or None, no_anchors=False, out=work / "segments"))
    questions_step.run(Namespace(segments=work / "segments", seed=args.seed, slice=150, pad=30, label_frames=20, episode_gap=5, out=work / "questions"))
    scenes_step.run(Namespace(record=record, segments=work / "segments", questions=work / "questions", region_groups=None, out=work / "scenes"))
    frames_step.run(Namespace(segments=work / "segments", questions=work / "questions", size=640, frame_size=1024, out=work / "frames"))
    expected = tree / "expected"
    expected.mkdir()
    shutil.copyfile(work / "segments" / "summary.json", expected / "segments_summary.json")
    shutil.copyfile(work / "questions" / "questions_key.json", expected / "questions_key.json")
    shutil.copyfile(work / "scenes" / "scenes.json", expected / "scenes.json")
    checks = {}
    if args.expected_questions:
        old = read_json(args.expected_questions)
        new = read_json(work / "questions" / "questions_key.json")
        checks["questions_equal_reference"] = old["questions"] == new["questions"]
        if not checks["questions_equal_reference"]:
            raise SystemExit("questions differ from the reference questions_key.json")
    if args.gold_answers:
        answers = read_json(args.gold_answers)
        meta = read_json(work / "questions" / "questions_key.json")["meta"]
        gold = {"meta": meta, "answers": {qid: {"map": mapping, "source": "human", "still_unsure": False} for qid, mapping in sorted(answers.items())},
                "note": "blind human answers (no pre-fill) for the first questions of this sample"}
        (expected / "gold_human.json").write_text(json.dumps(gold, indent=0) + "\n", encoding="utf-8")
        metrics_step.run(Namespace(questions=work / "questions" / "questions_key.json", gold=expected / "gold_human.json", scenes=work / "scenes" / "scenes.json", identity=work / "segments" / "identity_window.csv", sources="human", out=work / "metrics"))
        shutil.copyfile(work / "metrics" / "metrics.json", expected / "metrics.json")
    (expected / "run.json").write_text(json.dumps({"record": f"records/{args.record_name}", "hour": args.hour, "frames": info["f1"] - info["f0"] + 1, "seed": args.seed, "exclude_tags": exclude, "checks": checks}, indent=1) + "\n", encoding="utf-8")
    return checks


README = """# {name}

A one-minute sample for mouse-identity-gold: one record of the large arena ({site}), {n_mice} mice on the roster,
dark phase, {frames} frames at 30 fps (frames {f0}-{f1}, two 30-second video chunks).

    records/{record}/              record directory in the format the tools read (docs/formats.md)
      record.json, manifest.csv, arena/regions.json
      {hour}/frames.csv, visual_tracks.csv, tracks.csv, rfid.csv, video/raw_<chunk>.mp4 (HEVC 1024x1024)
    expected/                      what the tools produce on this sample (seed {seed})
      segments_summary.json, questions_key.json, scenes.json, run.json
      gold_human.json, metrics.json  blind human answers for the first questions and the metrics on them
    LICENSE-DATA.txt                CC BY 4.0

Card ids are pseudonymised (T01...; T20 is a card on the roster that no mouse carries: pass --exclude-tags T20).
Run it: scripts/verify_sample_release.sh <package dir> in the mouse-identity-gold repository.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--hour", required=True)
    parser.add_argument("--chunks", required=True, help="first-last chunk index, e.g. 4504-4505")
    parser.add_argument("--name", required=True)
    parser.add_argument("--record-name", default="rec1")
    parser.add_argument("--site", required=True, help="public site code")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--exclude-tags", default=None, help="real tags to exclude (written pseudonymised into expected/run.json)")
    parser.add_argument("--license-file", type=Path, required=True)
    parser.add_argument("--datacard", type=Path, help="DATACARD.md to put next to the tar")
    parser.add_argument("--gold-answers", type=Path)
    parser.add_argument("--expected-questions", type=Path)
    parser.add_argument("--tag-map-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    if args.tag_map_out.exists() or args.out.resolve() in args.tag_map_out.resolve().parents:
        raise SystemExit("--tag-map-out must be a new file outside the package")
    if "Attribution 4.0 International" not in args.license_file.read_text(encoding="utf-8"):
        raise SystemExit("--license-file must be the CC BY 4.0 text")
    with tempfile.TemporaryDirectory() as tmp:
        tree, work = Path(tmp) / "tree", Path(tmp) / "work"
        tree.mkdir()
        info = build_tree(args, tree)
        checks = expected_outputs(args, tree, info, work)
        shutil.copyfile(args.license_file, tree / "LICENSE-DATA.txt")
        (tree / "README.md").write_text(README.format(name=args.name, site=args.site, n_mice=info["roster"], frames=info["f1"] - info["f0"] + 1, f0=info["f0"], f1=info["f1"], record=args.record_name, hour=args.hour, seed=args.seed), encoding="utf-8")
        files = sorted(p for p in tree.rglob("*") if p.is_file())
        args.out.mkdir(parents=True)
        tar_path = args.out / f"{args.name}.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
            for p in files:
                info_t = tf.gettarinfo(str(p), arcname=f"{args.name}/{p.relative_to(tree).as_posix()}")
                info_t.mtime, info_t.uid, info_t.gid, info_t.uname, info_t.gname, info_t.mode = MTIME, 0, 0, "", "", 0o644
                with open(p, "rb") as handle:
                    tf.addfile(info_t, handle)
        (args.out / "MANIFEST.sha256").write_text("".join(f"{sha256(p)}  {args.name}/{p.relative_to(tree).as_posix()}\n" for p in files), encoding="utf-8")
    shutil.copyfile(args.license_file, args.out / "LICENSE-DATA.txt")
    if args.datacard:
        shutil.copyfile(args.datacard, args.out / "DATACARD.md")
    shutil.copyfile(ROOT / "scripts" / "verify_release.py", args.out / "verify_release.py")
    names = sorted(p.name for p in args.out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (args.out / "SHA256SUMS").write_text("".join(f"{sha256(args.out / n)}  {n}\n" for n in names), encoding="utf-8")
    args.tag_map_out.write_text(json.dumps({"package": args.name, "mapping": info["mapping"]}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "tar_bytes": tar_path.stat().st_size, "files": len(files), "frames": [info["f0"], info["f1"]], "checks": checks}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
