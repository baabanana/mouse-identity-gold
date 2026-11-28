"""Chain the gold answers and RFID anchors into per-mouse trajectories (docs/metrics.md, section on chains).

Nodes are the question items (letters = `in`, numbers = `out`) with their track and frame range, plus the stretches
of a track that no item covers. A gold answer (letter -> number n) joins the letter's node with number n's node; a
track that runs on between two questions without any contact joins the end of one question with the start of the
next. The connected components are chains. Only frames outside the contacts are trusted (no per-frame identity is
claimed for frames between a letter's `to` and a number's `from`). RFID anchors on trusted frames give each chain its
tag; the tags are then compared with the per-frame identity layer.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import metrics, stats
from .fileio import new_dir, read_json, write_atomic, write_json

Span = tuple[int, int]


@dataclass
class Node:
    index: int
    name: str
    track: int
    side: str                     # "in" | "out" | "free"
    first: int
    last: int
    qid: str = ""
    label: str = ""
    qlo: int = 0                  # first frame of the question window (orders the items of a track)
    spans: list[Span] = field(default_factory=list)   # trusted frame spans before conflicts are resolved (own frames + extensions)


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[max(ra, rb)] = min(ra, rb)
        return True


# ---------------------------------------------------------------------------------------------------------------------
# geometry on one track
# ---------------------------------------------------------------------------------------------------------------------

def merge_intervals(intervals: list[Span]) -> list[Span]:
    out: list[list[int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def complement(lo: int, hi: int, intervals: list[Span]) -> list[Span]:
    """Frames of [lo, hi] not covered by `intervals`, as maximal runs."""
    out: list[Span] = []
    cur = lo
    for a, b in merge_intervals([(max(a, lo), min(b, hi)) for a, b in intervals if b >= lo and a <= hi]):
        if a > cur:
            out.append((cur, a - 1))
        cur = max(cur, b + 1)
    if cur <= hi:
        out.append((cur, hi))
    return out


def free_left(contacts: list[Span], start: int, x: int) -> int:
    """Smallest frame f <= x (and >= start) such that no contact of the track touches frames [f, x - 1]."""
    ends = [c1 for c0, c1 in contacts if c0 <= x - 1]
    if not ends:
        return start
    return max(start, min(x, max(ends) + 1))


def free_right(contacts: list[Span], end: int, x: int) -> int:
    """Largest frame f >= x (and <= end) such that no contact of the track touches frames [x + 1, f]."""
    firsts = [c0 for c0, c1 in contacts if c1 >= x + 1]
    if not firsts:
        return end
    return min(end, max(x, min(firsts) - 1))


def contact_intervals(segments_doc: dict) -> dict[int, list[Span]]:
    """Per track the contact intervals of the events (events[].members[str(track)])."""
    out: dict[int, list[Span]] = defaultdict(list)
    for event in segments_doc.get("events", []):
        for track, intervals in (event.get("members") or {}).items():
            out[int(track)].extend((int(a), int(b)) for a, b in intervals)
    return {t: merge_intervals(v) for t, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# building the chains
# ---------------------------------------------------------------------------------------------------------------------

def sort_key(node: Node) -> tuple[int, int, int]:
    """Items of a track are ordered like their questions: by window start, a question's letters before its numbers.

    For questions whose windows do not overlap this is the order of the frames (a letter at its `from`, a number at its
    `to`; consecutive slices of an event share the boundary frame and a number comes first there). It also keeps
    "number of question k, letter of question k+1" in that order when two events are so close that the windows overlap.
    """
    return (node.qlo, 0 if node.side == "in" else 1, node.first)


def build(questions: list[dict], answers: dict, sources: list[str], contacts: dict[int, list[Span]], extent: dict[int, Span]) -> dict:
    allowed = set(sources)
    nodes: list[Node] = []
    by_item: dict[tuple[str, str, str], Node] = {}
    for question in questions:
        qlo = int(question["lo"]) if "lo" in question else min(int(i["from"]) for i in question["in"] + question["out"])
        for side in ("in", "out"):
            for item in question[side]:
                node = Node(len(nodes), f"{question['id']}:{side}:{item['label']}", int(item["track"]), side, int(item["from"]), int(item["to"]), question["id"], str(item["label"]), qlo)
                nodes.append(node)
                by_item[(question["id"], side, node.label)] = node

    items_of: dict[int, list[Node]] = defaultdict(list)
    for node in nodes:
        items_of[node.track].append(node)
    for track in items_of:
        items_of[track].sort(key=sort_key)

    dsu_pending: list[tuple[Node, Node, str, str]] = []     # (a, b, kind, answer source) in the order they were found
    stats_out: dict[str, Any] = {"gold_links": 0, "continuity_links": 0, "continuity_blocked": 0, "letters_gone": 0, "letters_unclear": 0, "questions_without_allowed_answer": 0,
                                 "questions_with_answer": 0, "duplicate_targets": [], "invalid_answers": [], "letters_without_answer": 0}

    # gold links
    for question in questions:
        entry = answers.get(question["id"])
        if entry is None or entry.get("source", "none") not in allowed:
            stats_out["questions_without_allowed_answer"] += 1
            continue
        stats_out["questions_with_answer"] += 1
        mapping = {str(k): str(v) for k, v in entry.get("map", {}).items()}
        out_labels = {str(item["label"]) for item in question["out"]}
        targets: dict[str, list[str]] = defaultdict(list)
        for item in question["in"]:
            letter = str(item["label"])
            value = mapping.get(letter)
            if value is None:
                stats_out["letters_without_answer"] += 1
            elif value == "gone":
                stats_out["letters_gone"] += 1
            elif value == "unclear":
                stats_out["letters_unclear"] += 1
            elif value in out_labels:
                targets[value].append(letter)
            else:
                stats_out["invalid_answers"].append(f"{question['id']}:{letter}={value}")
        for number, letters in sorted(targets.items()):
            if len(letters) > 1:
                stats_out["duplicate_targets"].append({"qid": question["id"], "number": number, "letters": sorted(letters)})
                continue                                   # two letters cannot be one mouse: no link at all
            dsu_pending.append((by_item[(question["id"], "in", letters[0])], by_item[(question["id"], "out", number)], "gold", str(entry.get("source", "none"))))

    # per track: continuity links, trusted spans of the items
    for track, its in sorted(items_of.items()):
        ts, te = extent.get(track, (min(n.first for n in its), max(n.last for n in its)))
        cts = contacts.get(track, [])
        for a, b in zip(its, its[1:]):
            if a.side == "out" and b.side == "in":
                lo, hi = sorted((a.last, b.first))
                blocked = hi - lo >= 2 and any(c0 <= hi - 1 and c1 >= lo + 1 for c0, c1 in cts)
                if blocked:
                    stats_out["continuity_blocked"] += 1
                else:
                    dsu_pending.append((a, b, "continuity", ""))
        for i, node in enumerate(its):
            node.spans = [(node.first, node.last)]
            if node.side == "in":
                bound = max((n.last for n in its[:i]), default=ts - 1) + 1
                start = max(free_left(cts, ts, node.first), bound)
                if start <= node.first - 1:
                    node.spans.append((start, node.first - 1))
            else:
                bound = min((n.first for n in its[i + 1:]), default=te + 1) - 1
                stop = min(free_right(cts, te, node.last), bound)
                if stop >= node.last + 1:
                    node.spans.append((node.last + 1, stop))

    # stretches no item covers (a track without any item is one stretch unless it has contacts); the question windows of a
    # track are not part of them (between a letter's `to` and a number's `from` nothing is trusted)
    windows: dict[int, list[Span]] = defaultdict(list)
    for question in questions:
        window = (int(question.get("lo", min(i["from"] for i in question["in"] + question["out"]))), int(question.get("hi", max(i["to"] for i in question["in"] + question["out"]))))
        for track in {int(i["track"]) for i in question["in"] + question["out"]}:
            windows[track].append(window)
    for track, (ts, te) in sorted(extent.items()):
        covered = [span for n in items_of.get(track, []) for span in n.spans] + contacts.get(track, []) + windows.get(track, [])
        for lo, hi in complement(ts, te, covered):
            node = Node(len(nodes), f"T{track}:{lo}-{hi}", track, "free", lo, hi)
            node.spans = [(lo, hi)]
            nodes.append(node)

    dsu = DSU(len(nodes))
    links = []
    stats_out["gold_links_by_source"] = {}
    for a, b, kind, source in dsu_pending:
        dsu.union(a.index, b.index)
        links.append({"type": kind, "a": a.name, "b": b.name})
        stats_out["gold_links" if kind == "gold" else "continuity_links"] += 1
        if kind == "gold":
            links[-1]["source"] = source                       # e.g. "rfid": the link comes from an answer taken from RFID
            stats_out["gold_links_by_source"][source] = stats_out["gold_links_by_source"].get(source, 0) + 1
    return {"nodes": nodes, "dsu": dsu, "links": links, "stats": stats_out}


def trusted_rows(nodes: list[Node], dsu: DSU, tracks: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """(track_id, frame_id, root) for every trusted track row, and the ambiguous frames that were dropped.

    A frame claimed by two different chains (overlapping question windows of one track whose letters and numbers belong
    to different mice) is dropped from both.
    """
    spans_by_track: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for node in nodes:
        root = dsu.find(node.index)
        for lo, hi in node.spans:
            spans_by_track[node.track].append((lo, hi, root))
    parts, ambiguous = [], []
    for track, part in tracks.groupby("track_id", sort=True):
        frames = np.sort(part["frame_id"].to_numpy(dtype=np.int64))
        owner = np.full(len(frames), -1, dtype=np.int64)
        clash = np.zeros(len(frames), dtype=bool)
        for lo, hi, root in spans_by_track.get(int(track), []):
            mask = (frames >= lo) & (frames <= hi)
            empty = mask & (owner == -1)
            owner[empty] = root
            clash |= mask & (owner != -1) & (owner != root)
        if clash.any():
            owner[clash] = -1
            bad = frames[clash]
            runs = np.split(bad, np.nonzero(np.diff(bad) > 1)[0] + 1)
            for run in runs:
                chains = sorted({r for lo, hi, r in spans_by_track[int(track)] if lo <= run[-1] and hi >= run[0]})
                ambiguous.append({"track": int(track), "first": int(run[0]), "last": int(run[-1]), "n_frames": int(len(run)), "roots": chains})
        keep = owner >= 0
        parts.append(pd.DataFrame({"track_id": int(track), "frame_id": frames[keep], "root": owner[keep]}))
    empty = pd.DataFrame({"track_id": np.array([], dtype=np.int64), "frame_id": np.array([], dtype=np.int64), "root": np.array([], dtype=np.int64)})
    trusted = pd.concat(parts, ignore_index=True) if parts else empty
    return trusted, ambiguous


def runs_of(frames: np.ndarray) -> list[list[int]]:
    frames = np.sort(np.asarray(frames, dtype=np.int64))
    if not len(frames):
        return []
    cuts = np.nonzero(np.diff(frames) > 1)[0] + 1
    return [[int(r[0]), int(r[-1])] for r in np.split(frames, cuts)]


def decide_tag(counts: Counter, mode: str, share: float) -> tuple[str | None, str]:
    if not counts:
        return None, "unlabelled"
    if len(counts) == 1:
        return next(iter(counts)), "tagged"
    ranked = counts.most_common()
    if mode == "majority" and ranked[0][1] / sum(counts.values()) >= share and (len(ranked) < 2 or ranked[0][1] > ranked[1][1]):
        return ranked[0][0], "majority"
    return None, "conflict"


def analyse(segments_doc: dict, tracks: pd.DataFrame, anchors: pd.DataFrame | None, identity: pd.DataFrame | None, questions: list[dict], answers: dict, sources: list[str],
            conflict: str = "off", majority_share: float = 0.8, roster: list[str] | None = None) -> dict:
    tracks = tracks[["frame_id", "track_id"]].drop_duplicates().astype(np.int64)
    extent = {int(t): (int(g["frame_id"].min()), int(g["frame_id"].max())) for t, g in tracks.groupby("track_id")}
    contacts = contact_intervals(segments_doc)
    built = build(questions, answers, sources, contacts, extent)
    nodes, dsu = built["nodes"], built["dsu"]
    trusted, ambiguous = trusted_rows(nodes, dsu, tracks)

    # chain ids: by first trusted frame, then smallest track
    min_track: dict[int, int] = {}
    for node in nodes:
        root = dsu.find(node.index)
        min_track[root] = min(min_track.get(root, node.track), node.track)
    first_frame = trusted.groupby("root")["frame_id"].min().to_dict() if len(trusted) else {}
    order = sorted(min_track, key=lambda r: (first_frame.get(r, 1 << 60), min_track[r], r))
    chain_id = {root: f"C{i + 1:04d}" for i, root in enumerate(order)}
    trusted["chain"] = trusted["root"].map(chain_id)
    nodes_of: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        nodes_of[chain_id[dsu.find(node.index)]].append(node.name)

    # anchors
    anchor_info: dict[str, Any] = {"file": anchors is not None, "total": 0, "used": 0, "dropped_untrusted": 0, "dropped_no_track_row": 0, "used_by_tag": {}}
    chain_tags: dict[str, Counter] = defaultdict(Counter)
    if anchors is not None and len(anchors):
        anchors = anchors.copy()
        anchors["tag"] = anchors["tag"].astype(str)
        anchors["frame_id"] = anchors["frame_id"].astype(np.int64)
        anchors["track_id"] = anchors["track_id"].astype(np.int64)
        anchor_info["total"] = int(len(anchors))
        has_row = anchors.merge(tracks.assign(_row=1), on=["frame_id", "track_id"], how="left")["_row"].notna()
        joined = anchors.merge(trusted[["track_id", "frame_id", "chain"]], on=["track_id", "frame_id"], how="left")
        used = joined[joined["chain"].notna()]
        anchor_info["used"] = int(len(used))
        anchor_info["dropped_no_track_row"] = int((~has_row.to_numpy()).sum())
        anchor_info["dropped_untrusted"] = int(len(anchors) - len(used) - anchor_info["dropped_no_track_row"])
        for (chain, tag), n in used.groupby(["chain", "tag"]).size().items():
            chain_tags[chain][tag] += int(n)
        anchor_info["used_by_tag"] = dict(Counter(used["tag"]))

    # chain records
    chain_rows: dict[str, pd.DataFrame] = {c: g for c, g in trusted.groupby("chain")} if len(trusted) else {}
    chains = []
    for root in order:
        cid = chain_id[root]
        tag, status = decide_tag(chain_tags.get(cid, Counter()), conflict, majority_share)
        part = chain_rows.get(cid)
        tracks_out = []
        n_frames = 0
        if part is not None:
            for track, g in part.groupby("track_id", sort=True):
                spans = runs_of(g["frame_id"].to_numpy())
                tracks_out.append({"track": int(track), "spans": spans, "n_frames": int(len(g))})
                n_frames += int(len(g))
        chains.append({"id": cid, "tag": tag, "status": status, "anchors": dict(sorted(chain_tags.get(cid, Counter()).items())), "tracks": tracks_out, "n_frames": n_frames,
                       "first_frame": min((t["spans"][0][0] for t in tracks_out), default=None), "last_frame": max((t["spans"][-1][1] for t in tracks_out), default=None),
                       "nodes": nodes_of[cid]})
    status_counts = Counter(c["status"] for c in chains)

    # consistency checks
    frames_of_chain: dict[str, pd.DataFrame] = {c: g for c, g in chain_rows.items()}
    self_overlaps = []
    for cid, g in frames_of_chain.items():
        dup = g[g.duplicated("frame_id", keep=False)]
        if len(dup):
            self_overlaps.append({"chain": cid, "n_frames": int(dup["frame_id"].nunique()), "tracks": sorted(int(t) for t in dup["track_id"].unique()), "first": int(dup["frame_id"].min()), "last": int(dup["frame_id"].max())})
    assigned = [c for c in chains if c["tag"] is not None]
    by_tag: dict[str, list[str]] = defaultdict(list)
    for c in assigned:
        by_tag[c["tag"]].append(c["id"])
    overlaps = []
    for tag, cids in sorted(by_tag.items()):
        if len(cids) < 2:
            continue
        tables = [frames_of_chain[c][["frame_id", "chain"]] for c in cids if c in frames_of_chain]
        if len(tables) < 2:
            continue
        table = pd.concat(tables, ignore_index=True).drop_duplicates()
        dup = table[table.duplicated("frame_id", keep=False)]
        pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
        for frame, g in dup.groupby("frame_id"):
            members = sorted(g["chain"])
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs[(members[i], members[j])].append(int(frame))
        for (a, b), frames in sorted(pairs.items()):
            overlaps.append({"tag": tag, "chains": [a, b], "n_frames": len(frames), "first": min(frames), "last": max(frames)})
    conflicts = [{"chain": c["id"], "anchors": c["anchors"], "n_frames": c["n_frames"], "tracks": [t["track"] for t in c["tracks"]]} for c in chains if c["status"] == "conflict"]
    known_tags = set(roster or [])
    known_tags |= {t for c in chains for t in c["anchors"]}
    if identity is not None:
        known_tags |= {str(v) for v in identity["mouse_id"].unique() if metrics.is_known(v)}
    never_seen = sorted(known_tags - set(by_tag))

    # frame-level comparison with the identity layer + coverage per tag
    f0, f1 = segments_doc.get("f0"), segments_doc.get("f1")
    window_frames = int(f1 - f0 + 1) if f0 is not None and f1 is not None else int(tracks["frame_id"].nunique())
    tag_of = {c["id"]: c["tag"] for c in chains}
    per_tag: dict[str, dict] = {}
    cover = trusted.assign(tag=trusted["chain"].map(tag_of)).dropna(subset=["tag"]) if len(trusted) else trusted.assign(tag=[])
    for tag in sorted(by_tag):
        g = cover[cover["tag"] == tag]
        per_tag[tag] = {"chains": len(by_tag[tag]), "rows": int(len(g)), "frames_covered": int(g["frame_id"].nunique()), "window_frames": window_frames, "coverage": (g["frame_id"].nunique() / window_frames) if window_frames else None}
    compare: dict[str, Any] = {"available": identity is not None}
    if identity is not None:
        ident = identity[["frame_id", "track_id", "mouse_id"]].drop_duplicates(["frame_id", "track_id"]).copy()
        ident["frame_id"] = ident["frame_id"].astype(np.int64)
        ident["track_id"] = ident["track_id"].astype(np.int64)
        ident["_present"] = True
        merged = cover.merge(ident, on=["frame_id", "track_id"], how="left")
        merged["missing"] = merged["_present"].isna()
        merged["mouse_id"] = merged["mouse_id"].where(merged["mouse_id"].notna(), "")
        known = merged["mouse_id"].map(metrics.is_known).astype(bool)
        merged["outcome"] = np.where(~known, "unknown", np.where(merged["mouse_id"] == merged["tag"], "correct", "wrong")) if len(merged) else np.array([], dtype=object)

        def summarise(g: pd.DataFrame) -> dict:
            c = Counter(g["outcome"])
            n = len(g)
            return {"rows": int(n), "correct": c["correct"], "wrong": c["wrong"], "unknown": c["unknown"], "missing_row": int(g["missing"].sum()),
                    "lenient": (c["correct"] / (c["correct"] + c["wrong"])) if c["correct"] + c["wrong"] else None, "strict": (c["correct"] / n) if n else None,
                    "coverage": ((c["correct"] + c["wrong"]) / n) if n else None}

        compare["overall"] = summarise(merged)
        compare["per_tag"] = {tag: summarise(merged[merged["tag"] == tag]) for tag in sorted(by_tag)}
        for tag, info in per_tag.items():
            info["identity"] = compare["per_tag"][tag]
        compare["note"] = "frame level: neighbouring frames are strongly correlated, so no confidence intervals are given"

    internal_errors = []
    if len(trusted):
        dup = trusted[trusted.duplicated(["track_id", "frame_id"], keep=False)]
        if len(dup):
            internal_errors.append({"error": "a track frame is trusted twice", "n": int(len(dup))})
    summary = {
        "n_nodes": len(nodes), "n_item_nodes": sum(1 for n in nodes if n.side != "free"), "n_free_nodes": sum(1 for n in nodes if n.side == "free"),
        "n_chains": len(chains), "chain_status": dict(status_counts), "links": built["stats"], "trusted_rows": int(len(trusted)), "window_frames": window_frames,
        "ambiguous_frames": {"n_frames": sum(a["n_frames"] for a in ambiguous), "runs": ambiguous,
                             "note": "frames claimed by two different chains (overlapping question windows on one track); dropped from both"},
        "anchors": anchor_info, "conflict_mode": conflict if conflict == "off" else {"mode": conflict, "share": majority_share},
        "conflicts": conflicts, "same_tag_overlaps": overlaps, "chains_with_two_tracks_on_one_frame": self_overlaps, "tags_never_seen": never_seen,
        "per_tag": per_tag, "identity_comparison": compare, "internal_errors": internal_errors,
        "sources": sources, "provisional": any(s != metrics.HUMAN for s in sources),
    }
    return {"chains": chains, "links": built["links"], "summary": summary}


# ---------------------------------------------------------------------------------------------------------------------
# report and command line
# ---------------------------------------------------------------------------------------------------------------------

def _pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value * 100:.{digits}f}%"


def render_report(result: dict) -> str:
    s, chains = result["summary"], result["chains"]
    lines = ["# 串链报告（chain）", ""]
    if s["provisional"]:
        lines += [f"> **暂定**：用了非人工来源 {', '.join(x for x in s['sources'] if x != metrics.HUMAN)} 的答案，链和卡号都不是金标准。", ""]
    lk = s["links"]
    lines += ["## 概览", "",
              f"- 节点 {s['n_nodes']}（题目条目 {s['n_item_nodes']}，没有题的轨迹段 {s['n_free_nodes']}）；链 {s['n_chains']}；可信轨迹帧 {s['trusted_rows']}（窗口 {s['window_frames']} 帧）",
              f"- 金标准连接 {lk['gold_links']}（按答案来源：{lk.get('gold_links_by_source', {})}）；轨迹连续性连接 {lk['continuity_links']}（被接触或漏掉的题挡住：{lk['continuity_blocked']}）",
              f"- 不连接的字母：gone {lk['letters_gone']}，unclear {lk['letters_unclear']}，没有答案 {lk['letters_without_answer']}；没有可用答案的题 {lk['questions_without_allowed_answer']}",
              f"- 答案自相矛盾（两个字母指向同一个数字，不连接）：{len(lk['duplicate_targets'])}；取值不合法：{len(lk['invalid_answers'])}",
              *( [f"- 来自 RFID 答案的连接（暂定，不是人确认的）：{'、'.join(l['a'].split(':')[0] + ' ' + l['a'].split(':')[2] + '→' + l['b'].split(':')[2] for l in result['links'] if l.get('source') == 'rfid')}"]
                 if any(l.get("source") == "rfid" for l in result["links"]) else [] ),
              f"- 链状态：{s['chain_status']}",
              f"- 歧义帧（两条链都声称，已从两边去掉）：{s['ambiguous_frames']['n_frames']}（{len(s['ambiguous_frames']['runs'])} 段）",
              f"- 内部错误：{len(s['internal_errors'])}" + ("" if not s["internal_errors"] else "  **必须检查**：" + str(s["internal_errors"])), ""]
    a = s["anchors"]
    lines += ["## RFID 锚点", "",
              f"- 总数 {a['total']}；落在可信帧上并用于定卡号 {a['used']}；落在不可信帧（事件内部、歧义帧）被丢弃 {a['dropped_untrusted']}；找不到轨迹行 {a['dropped_no_track_row']}", ""]
    lines += ["## 每只鼠覆盖的帧", ""]
    if s["per_tag"]:
        header = "| 卡号 | 链数 | 覆盖帧 | 窗口帧 | 覆盖率 |" + (" 一致 | 不一致 | 未知 | 宽口径 | 严口径 |" if s["identity_comparison"]["available"] else "")
        lines += [header, "|" + "|".join("---" for _ in header.strip("|").split("|")) + "|"]
        for tag, info in s["per_tag"].items():
            row = f"| {tag} | {info['chains']} | {info['frames_covered']} | {info['window_frames']} | {_pct(info['coverage'])} |"
            if s["identity_comparison"]["available"]:
                i = info["identity"]
                row += f" {i['correct']} | {i['wrong']} | {i['unknown']} | {_pct(i['lenient'])} | {_pct(i['strict'])} |"
            lines.append(row)
        lines.append("")
    else:
        lines += ["没有链得到卡号。", ""]
    lines += ["从未出现的卡号（名册里有、没有任何链用上）：" + (", ".join(s["tags_never_seen"]) or "无"), ""]
    cmp_ = s["identity_comparison"]
    lines += ["## 逐帧比对身份层（只比有卡号的链的可信帧）", ""]
    if cmp_["available"]:
        o = cmp_["overall"]
        lines += [f"- 行数 {o['rows']}：一致 {o['correct']}，不一致（别的已知卡号）{o['wrong']}，未知 {o['unknown']}（其中身份层没有这一行 {o['missing_row']}）",
                  f"- 宽口径 {_pct(o['lenient'])}（一致 /（一致 + 不一致））；严口径 {_pct(o['strict'])}（一致 / 全部）；有判断的比例 {_pct(o['coverage'])}",
                  "- 相邻帧高度相关，所以逐帧比例不给置信区间。事件内部的帧不比（团内不标逐帧身份）。", ""]
    else:
        lines += ["没有 identity_window.csv，未比对。", ""]
    lines += ["## 锚点冲突（一条链上出现多张卡）", ""]
    if s["conflicts"]:
        lines += ["| 链 | 各卡锚点数 | 帧数 | 轨迹 |", "|---|---|---|---|"]
        lines += [f"| {c['chain']} | {c['anchors']} | {c['n_frames']} | {c['tracks'][:8]}{'…' if len(c['tracks']) > 8 else ''} |" for c in s["conflicts"]]
        lines.append("")
    else:
        lines += ["没有。", ""]
    lines += ["## 同一张卡出现在两条时间重叠的链上", ""]
    if s["same_tag_overlaps"]:
        lines += ["| 卡号 | 链 | 重叠帧数 | 起 | 止 |", "|---|---|---|---|---|"]
        lines += [f"| {o['tag']} | {o['chains'][0]} / {o['chains'][1]} | {o['n_frames']} | {o['first']} | {o['last']} |" for o in s["same_tag_overlaps"]]
        lines.append("")
    else:
        lines += ["没有。", ""]
    lines += ["## 一条链在同一帧占了两条轨迹（链接错了的信号）", ""]
    if s["chains_with_two_tracks_on_one_frame"]:
        lines += ["| 链 | 轨迹 | 帧数 | 起 | 止 |", "|---|---|---|---|---|"]
        lines += [f"| {o['chain']} | {o['tracks']} | {o['n_frames']} | {o['first']} | {o['last']} |" for o in s["chains_with_two_tracks_on_one_frame"]]
        lines.append("")
    else:
        lines += ["没有。", ""]
    biggest = sorted(chains, key=lambda c: -c["n_frames"])[:15]
    lines += ["## 最长的 15 条链", "", "| 链 | 卡号 | 状态 | 帧数 | 轨迹数 | 锚点 |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['id']} | {c['tag'] or '-'} | {c['status']} | {c['n_frames']} | {len(c['tracks'])} | {c['anchors']} |" for c in biggest]
    lines.append("")
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    seg = Path(args.segments)
    segments_doc = read_json(seg / "segments.json")
    tracks = pd.read_csv(seg / "tracks_window.csv", usecols=["frame_id", "track_id"])
    anchors_path, identity_path = seg / "anchors.csv", seg / "identity_window.csv"
    anchors = pd.read_csv(anchors_path, dtype={"tag": str}, keep_default_na=False) if anchors_path.exists() else None
    if anchors is None:
        print(f"warning: {anchors_path} not found, no RFID anchors used", file=sys.stderr)
    identity = metrics.read_identity(identity_path) if identity_path.exists() else None
    questions_doc = read_json(args.questions)
    questions = questions_doc["questions"] if isinstance(questions_doc, dict) else questions_doc
    answers = read_json(args.gold)["answers"]
    roster = [t.strip() for t in args.roster.split(",") if t.strip()] if args.roster else None
    out = new_dir(Path(args.out))
    result = analyse(segments_doc, tracks, anchors, identity, questions, answers, metrics.parse_sources(args.sources), args.conflict, args.majority_share, roster)
    write_json(out / "chains.json", {"meta": {"sources": result["summary"]["sources"], "provisional": result["summary"]["provisional"], "n_chains": len(result["chains"])}, "chains": result["chains"], "links": result["links"]}, indent=1)
    write_json(out / "summary.json", result["summary"], indent=2, ensure_ascii=False)
    write_atomic(out / "chain_report.md", render_report(result))
    s = result["summary"]
    print(f"chains {s['n_chains']} {s['chain_status']}; anchors used {s['anchors']['used']}/{s['anchors']['total']}; internal errors {len(s['internal_errors'])}; wrote {out}")
    return 0


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--segments", required=True, type=Path, help="directory with segments.json, tracks_window.csv, anchors.csv and optionally identity_window.csv")
    parser.add_argument("--questions", required=True, type=Path, help="questions_key.json")
    parser.add_argument("--gold", required=True, type=Path, help="gold.json")
    parser.add_argument("--sources", default=metrics.HUMAN, help="comma separated answer sources used for the links (default: human; anything else is provisional)")
    parser.add_argument("--conflict", choices=["off", "majority"], default="off", help="what to do with a chain that has anchors of several tags (default: leave it unassigned)")
    parser.add_argument("--majority-share", type=float, default=0.8, help="share of the anchors the top tag needs with --conflict majority (default 0.8)")
    parser.add_argument("--roster", help="comma separated tags that should appear (adds to the 'never seen' check)")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.set_defaults(func=run)


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("chain", help="chain gold answers and RFID anchors into per-mouse identities", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run this step alone: `python -m idgold.chain --segments ...` (same arguments as `idgold chain`)."""
    parser = argparse.ArgumentParser(prog="idgold chain")
    _add_arguments(parser)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
