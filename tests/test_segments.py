from argparse import Namespace

import pandas as pd
import pytest

from idgold import segments
from idgold.fileio import read_json


def track(tid, frames, x, y=0, w=10, h=10):
    return [{"frame_id": f, "track_id": tid, "cx": x(f) if callable(x) else x, "cy": y, "w": w, "h": h} for f in frames]


def test_contact_uses_grown_boxes():
    # boxes 10 px wide, centres 18 px apart: the edges are 8 px apart; contact means edge gap <= margin
    tracks = pd.DataFrame(track(1, range(5), 0) + track(2, range(5), 18))
    assert segments.contact_episodes(tracks, margin=0, gap=5) == []
    assert segments.contact_episodes(tracks, margin=7, gap=5) == []
    assert segments.contact_episodes(tracks, margin=8, gap=5) == [{"a": 1, "b": 2, "first": 0, "last": 4}]


def test_episode_gap_splits_and_merges():
    frames = [0, 1, 2, 8, 9, 20]
    tracks = pd.DataFrame(track(1, frames, 0) + track(2, frames, 5))
    eps = segments.contact_episodes(tracks, margin=0, gap=5)
    assert [(e["first"], e["last"]) for e in eps] == [(0, 2), (8, 9), (20, 20)]


def test_events_and_segments_account_for_every_row():
    # 1 and 2 touch at 10-20, 2 and 3 touch at 25-30 (2's intervals link within 15 frames -> one event)
    t1 = track(1, range(0, 60), lambda f: 0 if 10 <= f <= 20 else -100)
    t2 = track(2, range(0, 60), 5)
    t3 = track(3, range(0, 60), lambda f: 10 if 25 <= f <= 30 else 200)
    tracks = pd.DataFrame(t1 + t2 + t3)
    episodes, events, intervals, segs = segments.cut(tracks, 0, 59, margin=0)
    contact = [e for e in events if e["kind"] == "contact"]
    assert len(contact) == 1 and set(contact[0]["members"]) == {1, 2, 3}
    summary = segments.summarise(0, episodes, events, intervals, segs, tracks)
    assert summary["rows_accounted"]
    # track 2 has one interval 10-30 -> two segments (before and after)
    s2 = [s for s in segs if s["track_id"] == 2]
    assert [(s["f_start"], s["f_end"], s["start_kind"], s["end_kind"]) for s in s2] == [(0, 9, "boundary", "event"), (31, 59, "event", "boundary")]


def test_gap_appear_disappear():
    t1 = track(1, range(0, 30), 0)  # dies at 29
    t2 = track(2, range(40, 100), 50)  # born at 40, 10 frames and 50 px later -> gap
    t3 = track(3, range(50, 60), 900)  # appear + disappear
    t4 = track(4, range(0, 100), 500, 500)
    tracks = pd.DataFrame(t1 + t2 + t3 + t4)
    _, events, _, segs = segments.cut(tracks, 0, 99, margin=0)
    kinds = sorted(e["kind"] for e in events)
    assert kinds == ["appear", "disappear", "gap"]
    gap = next(e for e in events if e["kind"] == "gap")
    assert (gap["first"], gap["last"]) == (29, 40)
    assert next(s for s in segs if s["track_id"] == 1)["to_event"] == gap["id"]
    assert next(s for s in segs if s["track_id"] == 2)["from_event"] == gap["id"]
    # too far in space: no gap
    _, events, _, _ = segments.cut(tracks, 0, 99, margin=0, gap_px=10)
    assert sorted(e["kind"] for e in events) == ["appear", "appear", "disappear", "disappear"]


def test_cluster_reads_weighted_centroid():
    reads = pd.DataFrame({"time": [10.1, 10.2, 10.3, 10.4, 10.5, 10.6], "tag": ["A"] * 6, "x": [0, 0, 0, 0, 60, 500], "y": [0] * 6, "reader": ["r1"] * 4 + ["r2", "r3"]})
    clusters, n_all, n_kept = segments.cluster_reads(reads, min_reads=5, radius=70)
    assert (n_all, n_kept) == (1, 1)
    row = clusters.iloc[0]
    assert row["cluster_reads"] == 5 and row["total"] == 6  # r3 is too far from the busiest reader
    assert row["x"] == pytest.approx(12.0)


def test_segment_command_on_synthetic_record(work):
    payload = read_json(work / "segments" / "segments.json")
    summary = read_json(work / "segments" / "summary.json")
    assert summary["rows_accounted"]
    assert summary["events_by_kind"] == {"appear": 1, "contact": 1, "disappear": 1, "gap": 1}
    assert payload["f0"] == 1000 and payload["f1"] == 1299 and payload["margin_px"] == 8.0
    anchors = pd.read_csv(work / "segments" / "anchors.csv", dtype={"tag": str})
    # T01 near track 1, T03 near track 3, T06 near track 6 twice; the unknown tag XXXX is not labellable
    assert sorted(zip(anchors["tag"], anchors["track_id"])) == [("T01", 1), ("T03", 3), ("T06", 6), ("T06", 6)]
    assert anchors["segment"].notna().all()
    assert summary["anchor_tags"] == 3 and summary["labellable_tags"] == 4
    identity = pd.read_csv(work / "segments" / "identity_window.csv", dtype={"mouse_id": str})
    assert len(identity) == summary["track_rows"]


def test_segment_refuses_existing_output(record, tmp_path):
    out = tmp_path / "exists"
    out.mkdir()
    args = Namespace(record=record, hour="2026-01-01_10h", frames=300, skip_frames=0, session=None, margin=8.0, margins=[], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=0.0, tags=None, exclude_tags=None, no_anchors=True, out=out)
    with pytest.raises(FileExistsError):
        segments.run(args)


def test_window_must_be_covered(record, tmp_path):
    from idgold import record as rec

    with pytest.raises(ValueError):
        rec.load_visual_tracks(record / "2026-01-01_10h", 1000, 5000)
