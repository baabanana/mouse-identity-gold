"""Answers from RFID for questions a person cannot judge (a mouse leaves through a tube and comes back): docs/0003.

Only the clean RFID anchors (`segments/anchors.csv`) are used, never the identity layer it is meant to evaluate.

Direct rule (the page's evidence, N seconds, default 20): a letter's tag is the last anchor on its track within N seconds
before the question's end, a number's tag the first anchor on its track within N seconds after the question's start;
in both cases the track has no contact between the anchor and the item's label frames.

Following (no time limit): when the direct rule finds nothing, walk the links `idgold chain` uses (human-confirmed
answers, a track running on between two questions without contact) backwards from a letter and forwards from a number
until an anchor; every item owns the contact-free stretch of its track around its label frames. The path is kept.

From tags to answers: a letter whose tag one number has -> that number; a letter whose tag is known while every number's
tag is known and none is it -> gone; anything else -> unclear, with the reason. A stored answer (`verdict: "rfid"`) keeps
the map that was computed when it was saved; `idgold merge` uses that map with source `rfid`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import chain
from .fileio import js_text, read_json, write_atomic

DEFAULT_SECONDS = 20.0
FPS = 30.0
GONE, UNCLEAR = "gone", "unclear"
AUTO_NOTE = "用户 2026-11-27 授权：按 RFID 和后续轨迹自动标注"


# ---------------------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Window:
    """Everything the rules need about one window: questions, anchors per track, contacts per track, frame times."""

    questions: list[dict]
    meta: dict
    anchors: dict[int, list[tuple[int, str, int, int]]]          # track -> [(frame, tag, cluster_reads, total)] by frame
    contacts: dict[int, list[tuple[int, int]]]                   # track -> merged contact intervals
    extent: dict[int, tuple[int, int]]                           # track -> (first frame, last frame)
    times: dict[int, float] = field(default_factory=dict)        # frame -> unix time

    def t(self, frame: int) -> float:
        """Seconds from the window's first frame (frame times when known, else 30 fps)."""
        f0 = int(self.meta["f0"])
        if self.times and int(frame) in self.times and f0 in self.times:
            return self.times[int(frame)] - self.times[f0]
        return (int(frame) - f0) / FPS

    def contact_between(self, track: int, a: int, b: int) -> bool:
        lo, hi = sorted((int(a), int(b)))
        return any(c0 <= hi and c1 >= lo for c0, c1 in self.contacts.get(track, []))

    def stretch(self, track: int, frame: int) -> tuple[int, int] | None:
        """The contact-free stretch of `track` containing `frame`, or None when the frame is inside a contact."""
        first, last = self.extent.get(track, (frame, frame))
        lo, hi = first, last
        for c0, c1 in self.contacts.get(track, []):
            if c0 <= frame <= c1:
                return None
            if c1 < frame:
                lo = max(lo, c1 + 1)
            elif c0 > frame:
                hi = min(hi, c0 - 1)
        return (lo, hi) if lo <= hi else None


def load_window(segments_dir: Path, questions_path: Path) -> Window:
    seg = Path(segments_dir)
    anchors_path = seg / "anchors.csv"
    if not anchors_path.exists():
        raise SystemExit(f"error: {anchors_path} not found (RFID anchors are needed)")
    questions_doc = read_json(questions_path)
    questions = questions_doc["questions"] if isinstance(questions_doc, dict) else questions_doc
    meta = questions_doc.get("meta", {}) if isinstance(questions_doc, dict) else {}
    anchors_df = pd.read_csv(anchors_path, dtype={"tag": str}, keep_default_na=False)
    anchors: dict[int, list[tuple[int, str, int, int]]] = defaultdict(list)
    for row in anchors_df.itertuples():
        anchors[int(row.track_id)].append((int(row.frame_id), str(row.tag), int(getattr(row, "cluster_reads", 0) or 0), int(getattr(row, "total", 0) or 0)))
    for track in anchors:
        anchors[track].sort()
    segments_doc = read_json(seg / "segments.json")
    contacts = chain.contact_intervals(segments_doc)
    tracks = pd.read_csv(seg / "tracks_window.csv", usecols=["frame_id", "track_id"])
    extent = {int(t): (int(g["frame_id"].min()), int(g["frame_id"].max())) for t, g in tracks.groupby("track_id")}
    times: dict[int, float] = {}
    frames_path = seg / "frames_window.csv"
    if frames_path.exists():
        frames = pd.read_csv(frames_path)
        times = dict(zip(frames["frame_id"].astype(int), frames["time"].astype(float)))
    if "f0" not in meta:
        meta = dict(meta, f0=min(int(q["lo"]) for q in questions) if questions else 0)
    return Window(questions, meta, dict(anchors), contacts, extent, times)


def human_answers(progress: dict) -> dict[str, dict]:
    """Human-confirmed maps of a progress snapshot, in the shape `chain.build` takes."""
    answers = ((progress.get("state") or {}).get("answers")) or {}
    return {qid: {"map": dict(r.get("map") or {}), "source": "human"} for qid, r in answers.items() if isinstance(r, dict) and r.get("confirmed") is True}


# ---------------------------------------------------------------------------------------------------------------------
# the rules
# ---------------------------------------------------------------------------------------------------------------------

def _read(win: Window, anchor: tuple[int, str, int, int], ref_frame: int, **extra: Any) -> dict:
    frame, tag, reads, total = anchor
    out = {"tag": tag, "frame": frame, "at": round(win.t(frame), 1), "dt": round(win.t(frame) - win.t(ref_frame), 1), "reads": f"{reads}/{total}"}
    out.update(extra)
    return out


def direct(win: Window, question: dict, side: str, item: dict, seconds: float = DEFAULT_SECONDS) -> dict | None:
    """The direct rule for one letter (`side="in"`) or number (`side="out"`); None when no anchor qualifies."""
    track = int(item["track"])
    if side == "in":
        ref = int(question["hi"])
        found = [a for a in win.anchors.get(track, []) if a[0] <= ref and win.t(ref) - win.t(a[0]) <= seconds and not win.contact_between(track, a[0], int(item["from"]))]
        best = max(found, default=None)
    else:
        ref = int(question["lo"])
        found = [a for a in win.anchors.get(track, []) if a[0] >= ref and win.t(a[0]) - win.t(ref) <= seconds and not win.contact_between(track, a[0], int(item["to"]))]
        best = min(found, default=None)
    return _read(win, best, ref, track=track, rule="direct") if best else None


class Links:
    """The graph `idgold chain` builds from human-confirmed answers and contact-free track continuity."""

    def __init__(self, win: Window, answers: dict[str, dict]):
        built = chain.build(win.questions, answers, ["human"], win.contacts, win.extent)
        self.answers = answers
        self.nodes = {n.name: n for n in built["nodes"] if n.side in ("in", "out")}
        self.on_track: dict[int, list] = defaultdict(list)
        for node in self.nodes.values():
            self.on_track[node.track].append(node)
        for track in self.on_track:
            self.on_track[track].sort(key=chain.sort_key)
        self.adjacent: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for link in built["links"]:
            self.adjacent[link["a"]].append((link["b"], link["type"]))
            self.adjacent[link["b"]].append((link["a"], link["type"]))


def follow(win: Window, links: Links, question: dict, side: str, item: dict) -> dict | None:
    """Nearest anchor along the links, backwards from a letter, forwards from a number, with the path; None if none."""
    start = f"{question['id']}:{side}:{item['label']}"
    if start not in links.nodes:
        return None
    previous: dict[str, tuple[str, str] | None] = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbour, kind in links.adjacent.get(current, []):
            if neighbour not in previous and neighbour in links.nodes:
                previous[neighbour] = (current, kind)
                queue.append(neighbour)
    lo, hi = int(question["lo"]), int(question["hi"])
    best: tuple[int, str, tuple[int, str, int, int]] | None = None
    tie_tags: set[str] = set()
    seen_tags: dict[str, int] = defaultdict(int)
    for name in previous:
        node = links.nodes[name]
        span = win.stretch(node.track, node.last if node.side == "in" else node.first)
        if span is None:
            continue
        for anchor in win.anchors.get(node.track, []):
            frame = anchor[0]
            if not span[0] <= frame <= span[1] or (side == "in" and frame > hi) or (side == "out" and frame < lo):
                continue
            seen_tags[anchor[1]] += 1
            key = frame if side == "in" else -frame
            if best is None or key > best[0]:
                best, tie_tags = (key, name, anchor), {anchor[1]}
            elif key == best[0]:
                tie_tags.add(anchor[1])
    if best is None:
        return {"tag": None, "rule": "follow", "stopped": why_stopped(win, links, question, side, previous)}
    path, current = [], best[1]
    while current is not None:
        node = links.nodes[current]
        step = previous[current]
        path.append({"item": current, "track": node.track, "via": step[1] if step else "start"})
        current = step[0] if step else None
    path.reverse()                    # from the start item to the item whose stretch has the anchor
    ref = hi if side == "in" else lo
    result = _read(win, best[2], ref, track=links.nodes[best[1]].track, rule="follow", path=path)
    if len(tie_tags) > 1:
        result["ambiguous"] = sorted(tie_tags)
    others = sorted(tag for tag in seen_tags if tag != best[2][1])
    if others:
        result["other_tags_on_the_way"] = others
    return result


def why_stopped(win: Window, links: Links, question: dict, side: str, reached: dict) -> dict:
    """Where a search without a read ended and why (for the report): the farthest item reached and what is beyond it."""
    nodes = [links.nodes[name] for name in reached]
    last = min(nodes, key=chain.sort_key) if side == "in" else max(nodes, key=chain.sort_key)
    items = links.on_track[last.track]
    i = items.index(last)
    near = items[i - 1] if side == "in" and i > 0 else (items[i + 1] if side == "out" and i + 1 < len(items) else None)
    where = {"item": last.name, "track": last.track, "at": round(win.t(last.first), 1)}
    if near is None:
        first, final = win.extent.get(last.track, (last.first, last.last))
        return dict(where, reason=("这条轨迹在这之前就开始了，之前没有题" if side == "in" else "这条轨迹在这之后就结束了，之后没有题")
                    + f"（轨迹 {rfid_mmss(win.t(first))}–{rfid_mmss(win.t(final))}）")
    qid = near.qid
    if near.side == last.side or (side == "in" and near.side == "in") or (side == "out" and near.side == "out"):
        answer = links.answers.get(qid)
        if answer is None:
            return dict(where, reason=f"{qid} 还没有人确认")
        value = (answer.get("map") or {}).get(near.label)
        return dict(where, reason=f"{qid} 里这只鼠（{near.label}）人答的是“{value}”，接不上")
    lo, hi = sorted((near.last, last.first) if side == "in" else (last.last, near.first))
    blocking = [(c0, c1) for c0, c1 in win.contacts.get(last.track, []) if c0 <= hi and c1 >= lo]
    if blocking:
        c0, c1 = blocking[0]
        return dict(where, reason=f"{qid} 和这一题之间，这条轨迹在 {rfid_mmss(win.t(c0))}–{rfid_mmss(win.t(c1))} 有一段接触，没有题覆盖")
    answer = links.answers.get(qid)
    if answer is None:
        return dict(where, reason=f"{qid} 还没有人确认")
    return dict(where, reason=f"{qid} 里没有字母对到这个数字" if near.side == "out" else f"{qid} 里这个字母没有对到数字")


def rfid_mmss(seconds: float) -> str:
    return mmss(seconds)


def same_track_any(win: Window, question: dict, side: str, item: dict) -> dict | None:
    """The nearest read on the item's own track ignoring contacts and time (shown for comparison only, never used)."""
    track = int(item["track"])
    if side == "in":
        ref = int(question["hi"])
        best = max((a for a in win.anchors.get(track, []) if a[0] <= ref), default=None)
    else:
        ref = int(question["lo"])
        best = min((a for a in win.anchors.get(track, []) if a[0] >= ref), default=None)
    if best is None:
        return None
    read = _read(win, best, ref, track=track, rule="same-track-any")
    read["contacts_between"] = win.contact_between(track, best[0], int(item["from"] if side == "in" else item["to"]))
    return read


def decide(letters: dict[str, str | None], numbers: dict[str, str | None]) -> tuple[dict[str, str], dict[str, str]]:
    """Answers from tags (None = no tag): ({letter: number | gone | unclear}, {letter: reason it is unclear})."""
    by_tag: dict[str, list[str]] = defaultdict(list)
    for number, tag in numbers.items():
        if tag:
            by_tag[tag].append(number)
    letter_tags: dict[str, list[str]] = defaultdict(list)
    for letter, tag in letters.items():
        if tag:
            letter_tags[tag].append(letter)
    all_numbers_known = all(tag for tag in numbers.values())
    unmatched_numbers = [n for n, tag in numbers.items() if tag and tag not in letter_tags]
    missing_letters = [l for l, tag in letters.items() if not tag]
    answer: dict[str, str] = {}
    why: dict[str, str] = {}
    for letter, tag in letters.items():
        if not tag:
            answer[letter], why[letter] = UNCLEAR, "这个字母没有读数"
        elif len(letter_tags[tag]) > 1:
            answer[letter], why[letter] = UNCLEAR, f"几个字母同一张卡 {tag}"
        elif len(by_tag.get(tag, [])) == 1:
            answer[letter] = by_tag[tag][0]
        elif len(by_tag.get(tag, [])) > 1:
            answer[letter], why[letter] = UNCLEAR, f"几个数字同一张卡 {tag}"
        elif all_numbers_known:
            answer[letter] = GONE
        else:
            answer[letter], why[letter] = UNCLEAR, "有数字没有读数，可能就是它"
    if unmatched_numbers and missing_letters:
        for letter in missing_letters:
            why[letter] = f"数字 {'、'.join(unmatched_numbers)} 的卡对不上任何字母，而这个字母没有读数"
    return answer, why


def evaluate(win: Window, question: dict, seconds: float = DEFAULT_SECONDS, links: Links | None = None) -> dict:
    """Evidence and answer of one question: direct rule only, or direct then following when `links` is given."""
    sides: dict[str, dict[str, dict]] = {"in": {}, "out": {}}
    for side in ("in", "out"):
        for item in question[side]:
            read = direct(win, question, side, item, seconds)
            entry: dict[str, Any] = {"track": int(item["track"])}
            if read is None and links is not None:
                read = follow(win, links, question, side, item)
                if read is not None and read.get("tag") is None:
                    entry["stopped"] = read["stopped"]
                    entry["same_track_any"] = same_track_any(win, question, side, item)
                    read = None
            if read is not None and read.get("ambiguous"):
                read = dict(read, tag=None)
            entry["read"] = read
            sides[side][str(item["label"])] = entry
    tags_in = {label: (x["read"] or {}).get("tag") for label, x in sides["in"].items()}
    tags_out = {label: (x["read"] or {}).get("tag") for label, x in sides["out"].items()}
    answer, why = decide(tags_in, tags_out)
    return {"id": question["id"], "kind": question.get("kind"), "from": round(win.t(int(question["lo"])), 1), "to": round(win.t(int(question["hi"])), 1),
            "seconds": seconds, "in": sides["in"], "out": sides["out"], "answer": answer, "unclear_because": why}


def mmss(seconds: float) -> str:
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    return f"{sign}{int(seconds // 60)}:{seconds % 60:04.1f}"


def summary_line(result: dict) -> str:
    """One line of evidence: letters' tags, numbers' tags, the answer."""
    def part(side: str) -> str:
        bits = []
        for label, x in result[side].items():
            read = x["read"]
            bits.append(f"{label}:{read['tag']}({read['dt']:+.1f}s{'' if read['rule'] == 'direct' else ', 顺着找'})" if read and read.get("tag") else f"{label}:没有读数")
        return " ".join(bits)
    answer = "，".join(f"{k}→{v}" for k, v in result["answer"].items())
    return f"字母 {part('in')}；数字 {part('out')}；推出 {answer}"


# ---------------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------------

def page_evidence(win: Window, seconds: float) -> dict:
    """What the check page shows (rfid.js): the direct rule for every question that has at least one read."""
    out = {}
    for question in win.questions:
        result = evaluate(win, question, seconds)
        if any(x["read"] for side in ("in", "out") for x in result[side].values()):
            out[question["id"]] = {
                "in": {k: ({"tag": x["read"]["tag"], "dt": x["read"]["dt"]} if x["read"] else None) for k, x in result["in"].items()},
                "out": {k: ({"tag": x["read"]["tag"], "dt": x["read"]["dt"]} if x["read"] else None) for k, x in result["out"].items()},
                "answer": result["answer"],
            }
    return {"seconds": seconds, "rule": "direct", "questions": out}


def run(args: argparse.Namespace) -> int:
    win = load_window(args.segments, args.questions)
    if args.js:
        js = Path(args.js)
        if js.exists() and not args.force:
            print(f"refused: {js} already exists (use --force to replace it)", file=sys.stderr)
            return 2
        data = page_evidence(win, args.seconds)
        write_atomic(js, js_text("GOLD_RFID", data), overwrite=bool(args.force))
        print(f"wrote {js}: {len(data['questions'])} questions with RFID reads (direct rule, {args.seconds:g} s)")
    if args.report or args.ids:
        links = None
        if args.state:
            links = Links(win, human_answers(read_json(args.state)))
        wanted = set(args.ids or []) or {q["id"] for q in win.questions}
        results = [evaluate(win, q, args.seconds, links) for q in win.questions if q["id"] in wanted]
        for result in results:
            print(f"{result['id']} {result['kind']} {mmss(result['from'])}-{mmss(result['to'])}: {summary_line(result)}")
        if args.report:
            write_atomic(Path(args.report), json.dumps({"seconds": args.seconds, "followed": links is not None, "questions": results}, ensure_ascii=False, indent=1), overwrite=False)
            print(f"wrote {args.report}")
    if not (args.js or args.report or args.ids):
        print("nothing to do: give --js and/or --report / --ids", file=sys.stderr)
        return 2
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("rfid", help="RFID evidence and answers for questions a person cannot judge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments", required=True, type=Path, help="segments directory (anchors.csv, segments.json, tracks_window.csv, frames_window.csv)")
    parser.add_argument("--questions", required=True, type=Path, help="questions_key.json")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help=f"N of the direct rule (default {DEFAULT_SECONDS:g})")
    parser.add_argument("--js", type=Path, help="write the page's evidence file (PAGE_DIR/rfid.js, direct rule only)")
    parser.add_argument("--force", action="store_true", help="replace an existing --js file")
    parser.add_argument("--state", type=Path, help="progress file: also follow tracks through its human-confirmed answers")
    parser.add_argument("--ids", nargs="*", help="only these questions (printed)")
    parser.add_argument("--report", type=Path, help="write the evidence (and answers) as JSON (must not exist)")
    parser.set_defaults(func=run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idgold")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["rfid", *(sys.argv[1:] if argv is None else argv)])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
