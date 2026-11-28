"""Cut a window of visual tracks into track segments and events (contact, gap, appear, disappear).

Only the tracker's visual tracks are used (no identity labels). Contact: the gap between the two boxes'
edges is at most `margin` px in x and in y (|dx| <= (w1 + w2) / 2 + margin, same for y). A pair's contact frames separated by <= `episode_gap` frames form one episode; each
track's episodes separated by <= `link_gap` frames form one interval of that track; intervals joined by an
actual pair contact form one contact event. A track is cut into segments at its intervals. Track ends and
starts without contact that are <= `gap_frames` apart in time and <= `gap_px` apart in space form a gap
event (track break); the rest are disappear / appear events. Optional RFID anchors label segments.
Defaults are the values used for the published 10-minute run (margin 8 px, 5 / 15 / 90 frames, 150 px).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import record as rec
from .fileio import new_dir, write_atomic, write_json

BOUNDARY_FRAMES = 2
CLUSTER_RADIUS_PX = 70.0
ANCHOR_ONLY_PX = 100.0
ANCHOR_NEAR_PX = 70.0
FPS = 30


class Union:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def contact_episodes(tracks: pd.DataFrame, margin: float, gap: int) -> list[dict]:
    """Pairwise contact episodes {a, b, first, last} (a < b are track ids)."""
    frames_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for frame, group in tracks.groupby("frame_id"):
        if len(group) < 2:
            continue
        ids = group["track_id"].to_numpy()
        cx, cy, w, h = (group[c].to_numpy() for c in ("cx", "cy", "w", "h"))
        near_x = np.abs(cx[:, None] - cx[None, :]) <= (w[:, None] + w[None, :]) / 2 + margin
        near_y = np.abs(cy[:, None] - cy[None, :]) <= (h[:, None] + h[None, :]) / 2 + margin
        for i, j in zip(*np.nonzero(np.triu(near_x & near_y, 1))):
            frames_by_pair[(int(min(ids[i], ids[j])), int(max(ids[i], ids[j])))].append(int(frame))
    episodes = []
    for pair, frames in frames_by_pair.items():
        start = previous = frames[0]
        for frame in frames[1:]:
            if frame - previous > gap:
                episodes.append({"a": pair[0], "b": pair[1], "first": start, "last": previous})
                start = frame
            previous = frame
        episodes.append({"a": pair[0], "b": pair[1], "first": start, "last": previous})
    return episodes


def track_intervals(episodes: list[dict], link_gap: int) -> tuple[list[dict], list[tuple[int, int]]]:
    """Merge each track's contacts into intervals; return intervals and each episode's two interval indices."""
    by_track: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        by_track[episode["a"]].append((index, "a", episode["first"]))
        by_track[episode["b"]].append((index, "b", episode["first"]))
    intervals: list[dict] = []
    owner: dict[tuple[int, str], int] = {}
    for track, items in by_track.items():
        items.sort(key=lambda item: item[2])
        current = None
        for index, side, _ in items:
            episode = episodes[index]
            if current is None or episode["first"] > current["last"] + link_gap:
                current = {"track": track, "first": episode["first"], "last": episode["last"], "index": len(intervals)}
                intervals.append(current)
            current["last"] = max(current["last"], episode["last"])
            owner[(index, side)] = current["index"]
    return intervals, [(owner[(i, "a")], owner[(i, "b")]) for i in range(len(episodes))]


def build_events(episodes: list[dict], link_gap: int) -> tuple[list[dict], list[dict]]:
    intervals, links = track_intervals(episodes, link_gap)
    union = Union(len(intervals))
    for left, right in links:
        union.join(left, right)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for interval in intervals:
        grouped[union.find(interval["index"])].append(interval)
    events = []
    for members in grouped.values():
        events.append({"first": min(m["first"] for m in members), "last": max(m["last"] for m in members), "intervals": sorted(members, key=lambda m: (m["first"], m["track"]))})
    events.sort(key=lambda e: e["first"])
    for number, event in enumerate(events):
        event["id"], event["kind"] = f"E{number:04d}", "contact"
        event["members"] = {}
        for interval in event["intervals"]:
            interval["event"] = event
            event["members"].setdefault(interval["track"], []).append([interval["first"], interval["last"]])
    return events, intervals


def build_segments(tracks: pd.DataFrame, intervals: list[dict], f0: int, f1: int) -> list[dict]:
    per_track: dict[int, list[dict]] = defaultdict(list)
    for interval in intervals:
        per_track[interval["track"]].append(interval)
    segments = []
    for track, group in tracks.groupby("track_id"):
        frames = np.sort(group["frame_id"].to_numpy())
        own = sorted(per_track.get(int(track), []), key=lambda m: m["first"])
        cursor, previous = int(frames[0]), None
        pieces = []
        for interval in own:
            pieces.append((cursor, interval["first"] - 1, previous, interval["event"]))
            cursor, previous = interval["last"] + 1, interval["event"]
        pieces.append((cursor, int(frames[-1]), previous, None))
        for start, end, before, after in pieces:
            inside = frames[(frames >= start) & (frames <= end)]
            if len(inside) == 0:
                continue
            first_frame, last_frame = int(inside[0]), int(inside[-1])
            segments.append(
                {
                    "track_id": int(track),
                    "f_start": first_frame,
                    "f_end": last_frame,
                    "n_frames": int(len(inside)),
                    "start_kind": "event" if before else ("boundary" if first_frame <= f0 + BOUNDARY_FRAMES else "birth"),
                    "end_kind": "event" if after else ("boundary" if last_frame >= f1 - BOUNDARY_FRAMES else "death"),
                    "from_event": before["id"] if before else None,
                    "to_event": after["id"] if after else None,
                }
            )
    segments.sort(key=lambda s: (s["f_start"], s["track_id"]))
    for number, segment in enumerate(segments):
        segment["id"] = f"S{number:04d}"
    return segments


def add_gap_events(segments: list[dict], tracks: pd.DataFrame, events: list[dict], max_frames: int, max_px: float) -> None:
    """Turn unexplained track ends / starts into gap, disappear and appear events (in place)."""
    position = {(int(t), int(f)): (x, y) for t, f, x, y in tracks[["track_id", "frame_id", "cx", "cy"]].itertuples(index=False)}
    deaths = [s for s in segments if s["end_kind"] == "death"]
    births = [s for s in segments if s["start_kind"] == "birth"]
    union = Union(len(deaths) + len(births))
    linked = set()
    for i, death in enumerate(deaths):
        dx, dy = position[(death["track_id"], death["f_end"])]
        for j, birth in enumerate(births):
            elapsed = birth["f_start"] - death["f_end"]
            if 0 < elapsed <= max_frames and birth["track_id"] != death["track_id"]:
                bx, by = position[(birth["track_id"], birth["f_start"])]
                if np.hypot(bx - dx, by - dy) <= max_px:
                    union.join(i, len(deaths) + j)
                    linked.update((i, len(deaths) + j))
    groups: dict[int, list[int]] = defaultdict(list)
    for k in linked:
        groups[union.find(k)].append(k)
    number = len(events)

    def register(kind: str, ins: list[dict], outs: list[dict]) -> None:
        nonlocal number
        first = min([s["f_end"] for s in ins] + [s["f_start"] for s in outs])
        last = max([s["f_end"] for s in ins] + [s["f_start"] for s in outs])
        event_id = f"E{number:04d}"
        number += 1
        events.append({"id": event_id, "kind": kind, "first": first, "last": last, "members": {}})
        for s in ins:
            s["to_event"], s["end_kind"] = event_id, "event"
        for s in outs:
            s["from_event"], s["start_kind"] = event_id, "event"

    for members in groups.values():
        register("gap", [deaths[k] for k in members if k < len(deaths)], [births[k - len(deaths)] for k in members if k >= len(deaths)])
    for i, death in enumerate(deaths):
        if i not in linked:
            register("disappear", [death], [])
    for j, birth in enumerate(births):
        if len(deaths) + j not in linked:
            register("appear", [], [birth])


def frames_inside(intervals: list[dict], tracks: pd.DataFrame) -> int:
    """Track rows that fall inside the track's own contact intervals."""
    by_track: dict[int, list[dict]] = defaultdict(list)
    for interval in intervals:
        by_track[interval["track"]].append(interval)
    total = 0
    for track, group in tracks.groupby("track_id"):
        frames = group["frame_id"].to_numpy()
        for interval in by_track.get(int(track), ()):
            total += int(((frames >= interval["first"]) & (frames <= interval["last"])).sum())
    return total


def summarise(margin: float, episodes: list[dict], events: list[dict], intervals: list[dict], segments: list[dict], tracks: pd.DataFrame) -> dict:
    inside = frames_inside(intervals, tracks)
    in_segments = sum(s["n_frames"] for s in segments)
    contact = [e for e in events if e["kind"] == "contact"]
    durations = [(e["last"] - e["first"] + 1) / FPS for e in contact] or [0.0]
    return {
        "margin_px": margin,
        "pair_episodes": len(episodes),
        "contact_events": len(contact),
        "segments": len(segments),
        "inside_%": round(100 * inside / max(1, len(tracks)), 1),
        "rows_accounted": inside + in_segments == len(tracks),
        "median_s": round(float(np.median(durations)), 2),
        "max_s": round(max(durations), 2),
        "max_tracks": max((len(e["members"]) for e in contact), default=0),
    }


def cut(tracks: pd.DataFrame, f0: int, f1: int, margin: float = 8.0, episode_gap: int = 5, link_gap: int = 15, gap_frames: int = 90, gap_px: float = 150.0) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Episodes, events, intervals and segments for one margin."""
    episodes = contact_episodes(tracks, margin, episode_gap)
    events, intervals = build_events(episodes, link_gap)
    segments = build_segments(tracks, intervals, f0, f1)
    add_gap_events(segments, tracks, events, gap_frames, gap_px)
    return episodes, events, intervals, segments


def cluster_reads(reads: pd.DataFrame, min_reads: int, radius: float) -> tuple[pd.DataFrame, int, int]:
    """One row per (tag, second): read-count-weighted centroid of the readers near the busiest reader."""
    binned = reads.assign(second=np.floor(reads["time"]).astype("int64"))
    per_reader = (
        binned.groupby(["tag", "second", "reader"], sort=False)
        .agg(n=("x", "size"), x=("x", "first"), y=("y", "first"), mean_time=("time", "mean"))
        .reset_index()
    )
    per_reader["total"] = per_reader.groupby(["tag", "second"])["n"].transform("sum")
    n_all = per_reader.groupby(["tag", "second"]).ngroups
    kept = per_reader[per_reader["total"] >= min_reads].copy()
    n_kept = kept.groupby(["tag", "second"]).ngroups
    if kept.empty:
        return pd.DataFrame(), n_all, 0
    best = kept.loc[kept.groupby(["tag", "second"])["n"].idxmax(), ["tag", "second", "x", "y"]].rename(columns={"x": "bx", "y": "by"})
    joined = kept.merge(best, on=["tag", "second"])
    near = joined[np.hypot(joined["x"] - joined["bx"], joined["y"] - joined["by"]) <= radius].copy()
    for column in ("x", "y", "mean_time"):
        near[f"w_{column}"] = near[column] * near["n"]
    grouped = near.groupby(["tag", "second"]).agg(
        wx=("w_x", "sum"), wy=("w_y", "sum"), wt=("w_mean_time", "sum"), cluster_reads=("n", "sum"), total=("total", "first")
    )
    readers = kept.groupby(["tag", "second"])["reader"].nunique().rename("readers")
    result = grouped.join(readers).reset_index()
    result["x"] = result["wx"] / result["cluster_reads"]
    result["y"] = result["wy"] / result["cluster_reads"]
    result["time"] = result["wt"] / result["cluster_reads"]
    return result.drop(columns=["wx", "wy", "wt"]), n_all, n_kept


ANCHOR_COLUMNS = ["tag", "second", "frame_id", "track_id", "segment", "d", "cluster_reads", "total"]


def find_anchors(reads: pd.DataFrame, frames: pd.DataFrame, tracks: pd.DataFrame, segments: list[dict], min_reads: int, lag: float) -> pd.DataFrame:
    """Clean RFID anchors: per-second read centroids with exactly one track within 100 px, at <= 70 px."""
    t0, t1 = frames["time"].iloc[0], frames["time"].iloc[-1]
    reads = reads[(reads["time"] >= t0 - 1) & (reads["time"] <= t1 + 1)]
    clusters, _, _ = cluster_reads(reads, min_reads, CLUSTER_RADIUS_PX)
    if clusters.empty:
        return pd.DataFrame(columns=ANCHOR_COLUMNS)
    clusters = clusters.reset_index(drop=True)
    clusters["read_id"] = np.arange(len(clusters))
    matched = rec.nearest_frame(clusters, frames, "time", lag)
    matched["frame_id"] = matched["frame_id"].astype("int64")
    pairs = matched[["read_id", "tag", "second", "x", "y", "frame_id", "cluster_reads", "total"]].merge(tracks[["frame_id", "track_id", "cx", "cy"]], on="frame_id", how="inner")
    pairs["d"] = np.hypot(pairs["cx"] - pairs["x"], pairs["cy"] - pairs["y"])
    near = pairs[pairs["d"] <= ANCHOR_ONLY_PX]
    alone = near[near.groupby("read_id")["d"].transform("size") == 1]
    alone = alone[alone["d"] <= ANCHOR_NEAR_PX].copy()
    lookup: dict[int, list[dict]] = defaultdict(list)
    for segment in segments:
        lookup[segment["track_id"]].append(segment)

    def segment_of(track: int, frame: int) -> str | None:
        for segment in lookup[track]:
            if segment["f_start"] <= frame <= segment["f_end"]:
                return segment["id"]
        return None

    alone["segment"] = [segment_of(int(t), int(f)) for t, f in zip(alone["track_id"], alone["frame_id"])]
    return alone[ANCHOR_COLUMNS].reset_index(drop=True)


def run(args: argparse.Namespace) -> int:
    record_dir = Path(args.record)
    hour_dir = record_dir / args.hour
    frames = rec.select_window(rec.load_frames(hour_dir), args.frames, args.skip_frames)
    f0, f1 = int(frames["frame_id"].iloc[0]), int(frames["frame_id"].iloc[-1])
    tracks = rec.load_visual_tracks(hour_dir, f0, f1)
    margins = sorted(set(args.margins) | {args.margin})
    rows, final = [], None
    for margin in margins:
        episodes, events, intervals, segments = cut(tracks, f0, f1, margin, args.episode_gap, args.link_gap, args.gap_frames, args.gap_px)
        rows.append(summarise(margin, episodes, events, intervals, segments, tracks))
        if margin == args.margin:
            final = (episodes, events, intervals, segments)
    episodes, events, intervals, segments = final

    anchors = pd.DataFrame(columns=ANCHOR_COLUMNS)
    tag_count = 0
    if (hour_dir / "rfid.csv").exists() and not args.no_anchors:
        allow = frozenset(args.tags.split(",")) if args.tags else None
        exclude = frozenset(args.exclude_tags.split(",")) if args.exclude_tags else frozenset()
        tags = rec.valid_tags(record_dir, allow, exclude)
        tag_count = len(tags)
        anchors = find_anchors(rec.load_reads(hour_dir, tags), frames, tracks, segments, args.min_reads, args.lag)
    identity = rec.load_identity(hour_dir, f0, f1)

    seg = pd.DataFrame(segments)
    in_counts, out_counts = seg["to_event"].value_counts(), seg["from_event"].value_counts()
    table = pd.DataFrame([{"id": e["id"], "kind": e["kind"], "first": e["first"], "last": e["last"], "duration_s": (e["last"] - e["first"] + 1) / FPS, "tracks": len(e["members"]), "n_in": int(in_counts.get(e["id"], 0)), "n_out": int(out_counts.get(e["id"], 0))} for e in events])
    contact = table[table["kind"] == "contact"]
    in_segments = anchors.dropna(subset=["segment"]) if len(anchors) else anchors
    two_tags = int((in_segments.groupby("segment")["tag"].nunique() > 1).sum()) if len(in_segments) else 0
    summary = {
        "f0": f0,
        "f1": f1,
        "frames": int(len(frames)),
        "track_rows": int(len(tracks)),
        "tracks": int(tracks["track_id"].nunique()),
        "segments": int(len(seg)),
        "events": int(len(table)),
        "events_by_kind": {k: int(v) for k, v in table["kind"].value_counts().sort_index().items()},
        "rows_accounted": bool(rows[margins.index(args.margin)]["rows_accounted"]),
        "sensitivity": rows,
        "anchor_seconds": int(len(anchors)),
        "anchor_seconds_in_segments": int(len(in_segments)),
        "anchor_tags": int(anchors["tag"].nunique()) if len(anchors) else 0,
        "labellable_tags": tag_count,
        "segments_with_anchors": int(in_segments["segment"].nunique()) if len(in_segments) else 0,
        "segments_with_two_tags": two_tags,
        "identity_rows": None if identity is None else int(len(identity)),
    }
    lines = [
        f"frames {f0}-{f1} ({len(frames)}), track rows {len(tracks)}, tracks {tracks['track_id'].nunique()}",
        "",
        "## sensitivity to box margin",
        pd.DataFrame(rows).to_string(index=False),
        "",
        f"## final (margin {args.margin:g} px): segments {len(seg)}, events {len(table)}",
        table.groupby("kind").agg(n=("id", "size"), median_s=("duration_s", "median"), max_s=("duration_s", "max"), max_tracks=("tracks", "max")).round(2).to_string(),
        "",
        "## contact events by (in, out)",
        contact.groupby(["n_in", "n_out"]).size().sort_values(ascending=False).head(14).to_string() if len(contact) else "none",
        "",
        "## largest contact events",
        contact.sort_values("tracks", ascending=False).head(8).round(2).to_string(index=False) if len(contact) else "none",
        "",
        "## anchors",
        f"anchor seconds {summary['anchor_seconds']}, in segments {summary['anchor_seconds_in_segments']}, tags {summary['anchor_tags']}/{tag_count}, segments with anchors {summary['segments_with_anchors']}/{len(seg)}",
        f"segments with anchors of 2+ different tags: {two_tags}",
    ]
    out = new_dir(Path(args.out))
    payload = {
        "session": record_dir.name if args.session is None else args.session,
        "hour": args.hour,
        "f0": f0,
        "f1": f1,
        "margin_px": float(args.margin),
        "segments": segments,
        "events": [{k: v for k, v in e.items() if k != "intervals"} | {"members": {str(t): spans for t, spans in e["members"].items()}} for e in events],
    }
    write_json(out / "segments.json", payload)
    write_atomic(out / "tracks_window.csv", tracks.to_csv(index=False))
    write_atomic(out / "frames_window.csv", frames.to_csv(index=False))
    write_atomic(out / "anchors.csv", anchors.to_csv(index=False))
    if identity is not None:
        write_atomic(out / "identity_window.csv", identity.to_csv(index=False))
    write_json(out / "summary.json", summary, indent=1)
    text = "\n".join(lines) + "\n"
    write_atomic(out / "report.txt", text)
    print(text, flush=True)
    return 0 if summary["rows_accounted"] else 1


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("segment", help="cut a window of visual tracks into track segments and events", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", type=Path, required=True, help="record directory (record.json, manifest.csv, arena/, <hour>/)")
    p.add_argument("--hour", required=True, help="hour directory name, e.g. 2026-11-03_21h")
    p.add_argument("--frames", type=int, default=18000, help="window length in frames (default 18000 = 10 min at 30 fps)")
    p.add_argument("--skip-frames", type=int, default=0, help="frames to skip from the start of the hour")
    p.add_argument("--session", help="name stored in the outputs (default: the record directory name)")
    p.add_argument("--margin", type=float, default=8.0, help="box growth in px for contact (default 8)")
    p.add_argument("--margins", type=float, nargs="*", default=[], help="extra margins for the sensitivity table")
    p.add_argument("--episode-gap", type=int, default=5)
    p.add_argument("--link-gap", type=int, default=15)
    p.add_argument("--gap-frames", type=int, default=90)
    p.add_argument("--gap-px", type=float, default=150.0)
    p.add_argument("--min-reads", type=int, default=5, help="reads per tag-second for an RFID anchor")
    p.add_argument("--lag", type=float, default=-0.2, help="RFID time shift in seconds before matching frames")
    p.add_argument("--tags", help="comma-separated allow list of tags (default: the record's roster)")
    p.add_argument("--exclude-tags", help="comma-separated tags to ignore (e.g. a mis-registered card)")
    p.add_argument("--no-anchors", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run)
