"""Tracking accuracy against the gold answers: tracker (visual tracks) and identity layer (RFID mouse_id per frame).

Definitions are in docs/metrics.md. In short, per letter (one start box of a question):

- tracker answer = the end number whose `out` item has the same track as the letter's `in` item, else "gone";
- tracker outcome vs gold: correct / swap / broken / false_continue (gold "unclear" is counted apart, not in the denominator);
- identity layer: s = tag of the letter's box, e = tag of the gold end box, compared as correct / wrong / unresolved.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import stats
from .fileio import new_dir, read_json, write_atomic, write_json

SPECIAL = {"gone", "unclear"}
TRACKER_SCORED = ("correct", "swap", "broken", "false_continue")
IDENTITY_SCORED = ("correct", "wrong", "unresolved")
UNKNOWN_IDS = {"", "unknown", "missing", "nan", "none", "null"}   # "missing": no identity row for the item (IdentityIndex.item)
HUMAN = "human"
GROUP_ORDER = ["1", "2", "3", "4+"]

LETTER_COLUMNS = ["qid", "kind", "scene", "letter", "gold", "tracker", "tracker_outcome", "s", "e", "identity_outcome", "source", "group_size", "identity_note", "provisional"]


# ---------------------------------------------------------------------------------------------------------------------
# identity layer lookup
# ---------------------------------------------------------------------------------------------------------------------

def is_known(mouse_id: Any) -> bool:
    """True for a real tag; "unknown", empty and missing values are not tags."""
    return str(mouse_id).strip().lower() not in UNKNOWN_IDS


class IdentityIndex:
    """identity_window.csv (frame_id, track_id, mouse_id) indexed by track for fast per-item lookups."""

    def __init__(self, frame: pd.DataFrame):
        self.n_rows = len(frame)
        self._by_track: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(frame):
            frame = frame.sort_values(["track_id", "frame_id"], kind="stable")
            for track, part in frame.groupby("track_id", sort=False):
                self._by_track[int(track)] = (part["frame_id"].to_numpy(dtype=np.int64), part["mouse_id"].to_numpy(dtype=object))

    @classmethod
    def read(cls, path: Path) -> "IdentityIndex":
        return cls(read_identity(path))

    def item(self, track: int, first: int, last: int) -> dict:
        """Identity of one question item: the tag a track carries over frames [first, last] (inclusive).

        - rows = identity rows of this track in the range (frames without a row are ignored); none -> "missing";
        - known rows = rows whose mouse_id is a real tag;
        - if known rows are a strict majority of all rows: the most common known tag (a tie between tags -> "unknown");
        - otherwise "unknown" (even if one tag is the plurality).
        """
        entry = self._by_track.get(int(track))
        if entry is None:
            return {"id": "missing", "rows": 0, "known": 0, "share": None, "tie": False}
        frames, ids = entry
        left, right = np.searchsorted(frames, first, side="left"), np.searchsorted(frames, last, side="right")
        values = ids[left:right]
        rows = len(values)
        if rows == 0:
            return {"id": "missing", "rows": 0, "known": 0, "share": None, "tie": False}
        known = [v for v in values if is_known(v)]
        if 2 * len(known) <= rows:
            return {"id": "unknown", "rows": rows, "known": len(known), "share": None, "tie": False}
        counts = Counter(known).most_common()
        top = counts[0][1]
        leaders = sorted(tag for tag, count in counts if count == top)
        if len(leaders) > 1:
            return {"id": "unknown", "rows": rows, "known": len(known), "share": top / rows, "tie": True}
        return {"id": leaders[0], "rows": rows, "known": len(known), "share": top / len(known), "tie": False}


def read_identity(path: Path) -> pd.DataFrame:
    """Read identity_window.csv. mouse_id stays a string (tags such as `0815` or `1E5` must not become numbers)."""
    frame = pd.read_csv(path, usecols=["frame_id", "track_id", "mouse_id"], dtype={"mouse_id": str}, keep_default_na=False)
    frame["frame_id"] = frame["frame_id"].astype(np.int64)
    frame["track_id"] = frame["track_id"].astype(np.int64)
    return frame


# ---------------------------------------------------------------------------------------------------------------------
# per-letter evaluation
# ---------------------------------------------------------------------------------------------------------------------

def tracker_map(question: dict) -> dict[str, str]:
    """Tracker answer per letter: the end number whose out item has the same track, else "gone"."""
    number_of: dict[int, str] = {}
    for item in question["out"]:
        number_of.setdefault(int(item["track"]), str(item["label"]))
    return {str(item["label"]): number_of.get(int(item["track"]), "gone") for item in question["in"]}


def tracker_outcome(gold: str, tracker: str) -> str:
    if gold == "unclear":
        return "unclear"
    if gold == tracker:
        return "correct"
    if gold == "gone":
        return "false_continue"
    return "broken" if tracker == "gone" else "swap"


def group_label(n_letters: int) -> str:
    return "4+" if n_letters >= 4 else str(n_letters)


def identity_outcome(gold: str, s: dict, e_by_number: dict[str, dict]) -> tuple[str, str, str]:
    """(outcome, e shown, note) for the identity layer. Outcomes: correct, wrong, unresolved, unclear."""
    if gold == "unclear":
        return "unclear", "", ""
    if not is_known(s["id"]):
        return "unresolved", "", f"s_{s['id']}"
    if gold == "gone":
        jumped = sorted(number for number, e in e_by_number.items() if is_known(e["id"]) and e["id"] == s["id"])
        if jumped:
            return "wrong", "", "label_jumped_to_out=" + "+".join(jumped)
        return "correct", "", ""
    e = e_by_number[gold]
    if not is_known(e["id"]):
        return "unresolved", e["id"], f"e_{e['id']}"
    return ("correct" if e["id"] == s["id"] else "wrong"), e["id"], ""


def build_letters(questions: list[dict], answers: dict, sources: list[str], scenes: dict | None, identity: IdentityIndex | None) -> tuple[list[dict], dict]:
    """One record per (question, letter) for the questions whose gold answer comes from one of `sources`."""
    allowed = set(sources)
    counts: dict[str, Any] = {"questions_in_key": len(questions), "no_gold": 0, "excluded_by_source": Counter(), "gold_not_in_key": 0, "missing_letters": 0, "extra_letters": 0, "invalid_gold": [], "questions_used": 0, "used_by_source": Counter()}
    known_ids = {q["id"] for q in questions}
    counts["gold_not_in_key"] = sum(1 for qid in answers if qid not in known_ids)
    provisional = any(src != HUMAN for src in allowed)
    letters: list[dict] = []
    for question in questions:
        qid = question["id"]
        entry = answers.get(qid)
        if entry is None:
            counts["no_gold"] += 1
            continue
        source = entry.get("source", "none")
        if source not in allowed:
            counts["excluded_by_source"][source] += 1
            continue
        counts["questions_used"] += 1
        counts["used_by_source"][source] += 1
        mapping = {str(k): str(v) for k, v in entry.get("map", {}).items()}
        in_labels = [str(item["label"]) for item in question["in"]]
        out_labels = {str(item["label"]) for item in question["out"]}
        counts["extra_letters"] += sum(1 for k in mapping if k not in in_labels)
        tracker = tracker_map(question)
        scene = ""
        if scenes is not None:
            scene = str(scenes.get(qid, {}).get("scene", "unknown"))
        group = group_label(len(question["in"]))
        e_cache: dict[str, dict] = {}
        if identity is not None:
            e_cache = {str(item["label"]): identity.item(item["track"], item["from"], item["to"]) for item in question["out"]}
        for item in question["in"]:
            letter = str(item["label"])
            if letter not in mapping:
                counts["missing_letters"] += 1
                continue
            gold = mapping[letter]
            if gold not in SPECIAL and gold not in out_labels:
                counts["invalid_gold"].append(f"{qid}:{letter}={gold}")
                continue
            record = {"qid": qid, "kind": question["kind"], "scene": scene, "letter": letter, "gold": gold, "tracker": tracker[letter], "source": source, "group_size": group, "provisional": "yes" if source != HUMAN else "",
                      "s": "", "e": "", "identity_outcome": "", "identity_note": ""}
            record["tracker_outcome"] = "n/a_gap" if question["kind"] == "gap" else tracker_outcome(gold, tracker[letter])
            if identity is not None:
                s = identity.item(item["track"], item["from"], item["to"])
                outcome, e_shown, note = identity_outcome(gold, s, e_cache)
                record.update({"s": s["id"], "e": e_shown, "identity_outcome": outcome, "identity_note": note})
            letters.append(record)
    counts["excluded_by_source"] = dict(counts["excluded_by_source"])
    counts["used_by_source"] = dict(counts["used_by_source"])
    counts["provisional"] = provisional
    return letters, counts


# ---------------------------------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------------------------------

def _question_rate(per_question: dict[str, list[str]], ok: set[str], eligible=None) -> dict:
    """Share of questions whose scored letters all have an outcome in `ok`."""
    n = good = 0
    for outcomes in per_question.values():
        scored = [o for o in outcomes if eligible is None or eligible(o)]
        if not scored:
            continue
        n += 1
        good += all(o in ok for o in scored)
    return stats.rate(good, n)


def tracker_block(records: Iterable[dict]) -> dict:
    """Tracker numbers for the contact-type letters among `records` (gap letters are ignored)."""
    recs = [r for r in records if r["kind"] != "gap"]
    counts = Counter(r["tracker_outcome"] for r in recs)
    n = sum(counts[k] for k in TRACKER_SCORED)
    per_question: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        per_question[r["qid"]].append(r["tracker_outcome"])
    return {
        "n_letters": n,
        "n_questions_all": len(per_question),
        "counts": {k: counts[k] for k in (*TRACKER_SCORED, "unclear")},
        "letter_accuracy": stats.rate(counts["correct"], n),
        "error_shares": {k: stats.rate(counts[k], n) for k in ("swap", "broken", "false_continue")},
        "question_accuracy": _question_rate(per_question, {"correct"}, eligible=lambda o: o != "unclear"),
    }


def identity_block(records: Iterable[dict]) -> dict:
    recs = [r for r in records if r["identity_outcome"]]
    counts = Counter(r["identity_outcome"] for r in recs)
    correct, wrong, unresolved = counts["correct"], counts["wrong"], counts["unresolved"]
    per_question: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        per_question[r["qid"]].append(r["identity_outcome"])
    return {
        "n_letters": correct + wrong + unresolved,
        "n_questions_all": len(per_question),
        "counts": {"correct": correct, "wrong": wrong, "unresolved": unresolved, "unclear": counts["unclear"]},
        "lenient": stats.rate(correct, correct + wrong),
        "strict": stats.rate(correct, correct + wrong + unresolved),
        "coverage": stats.rate(correct + wrong, correct + wrong + unresolved),
        "question_strict": _question_rate(per_question, {"correct"}, eligible=lambda o: o != "unclear"),
        "question_lenient": _question_lenient(per_question),
        "unresolved_reasons": dict(Counter(r["identity_note"] for r in recs if r["identity_outcome"] == "unresolved")),
    }


def _question_lenient(per_question: dict[str, list[str]]) -> dict:
    """Questions with at least one resolved letter and no wrong letter, out of questions with at least one resolved letter."""
    n = good = 0
    for outcomes in per_question.values():
        resolved = [o for o in outcomes if o in ("correct", "wrong")]
        if not resolved:
            continue
        n += 1
        good += all(o == "correct" for o in resolved)
    return stats.rate(good, n)


def _ordered(keys: Iterable[str], counts: Counter, order: list[str] | None = None) -> list[str]:
    keys = list(keys)
    if order:
        return [k for k in order if k in keys] + sorted(k for k in keys if k not in order)
    return sorted(keys, key=lambda k: (-counts[k], k))


def breakdown(records: list[dict], field: str, order: list[str] | None = None, with_identity: bool = True) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[str(r[field])].append(r)
    counts = Counter({k: len(v) for k, v in groups.items()})
    out = {}
    for key in _ordered(groups, counts, order):
        out[key] = {"tracker": tracker_block(groups[key]), "identity": identity_block(groups[key]) if with_identity else None}
    return out


def compute(questions: list[dict], answers: dict, sources: list[str], scenes: dict | None = None, identity: IdentityIndex | None = None) -> tuple[dict, list[dict]]:
    letters, counts = build_letters(questions, answers, sources, scenes, identity)
    has_identity = identity is not None
    present_sources = sorted({r["source"] for r in letters})
    provisional = counts["provisional"]
    result: dict[str, Any] = {
        "meta": {"sources": sources, "sources_present": present_sources, "provisional": provisional, "provisional_sources": sorted(s for s in sources if s != HUMAN),
                 "note": "provisional: includes non-human answers; only source=human is gold" if provisional else "gold: human-confirmed answers only",
                 "scenes": scenes is not None, "identity": has_identity, "n_letters": len(letters)},
        "inputs": counts,
    }
    by_kind = breakdown(letters, "kind", ["contact", "gap"], with_identity=has_identity)
    tracker: dict[str, Any] = {
        "applies_to": "contact",
        "note": "gap questions are 'broken' by construction (the in and out items are different tracks), so they are not scored for the tracker; see the identity layer",
        "overall": tracker_block(letters),
        "by_kind": {"contact": by_kind.get("contact", {"tracker": tracker_block([])})["tracker"],
                    "gap": {"not_applicable": True, "n_letters": sum(1 for r in letters if r["kind"] == "gap"), "n_questions": len({r["qid"] for r in letters if r["kind"] == "gap"}), "reason": "tracker is broken by construction"}},
    }
    contact = [r for r in letters if r["kind"] != "gap"]
    if scenes is not None:
        tracker["by_scene"] = {k: v["tracker"] for k, v in breakdown(contact, "scene", with_identity=False).items()}
    tracker["by_group_size"] = {k: v["tracker"] for k, v in breakdown(contact, "group_size", GROUP_ORDER, with_identity=False).items()}
    if len(present_sources) > 1:
        tracker["by_source"] = {k: dict(v["tracker"], provisional=k != HUMAN) for k, v in breakdown(contact, "source", [HUMAN], with_identity=False).items()}
    result["tracker"] = tracker
    if has_identity:
        ident: dict[str, Any] = {"available": True, "overall": identity_block(letters), "by_kind": {k: v["identity"] for k, v in by_kind.items()}}
        if scenes is not None:
            ident["by_scene"] = {k: v["identity"] for k, v in breakdown(letters, "scene").items()}
        ident["by_group_size"] = {k: v["identity"] for k, v in breakdown(letters, "group_size", GROUP_ORDER).items()}
        if len(present_sources) > 1:
            ident["by_source"] = {k: dict(v["identity"], provisional=k != HUMAN) for k, v in breakdown(letters, "source", [HUMAN]).items()}
        result["identity"] = ident
    else:
        result["identity"] = {"available": False}
    return result, letters


# ---------------------------------------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------------------------------------

def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _tracker_rows(groups: dict[str, dict]) -> list[list[str]]:
    rows = []
    for key, b in groups.items():
        c = b["counts"]
        rows.append([key, str(b["n_letters"]), str(c["correct"]), str(c["swap"]), str(c["broken"]), str(c["false_continue"]), str(c["unclear"]), stats.fmt_rate(b["letter_accuracy"]), stats.fmt_rate(b["question_accuracy"])])
    return rows


TRACKER_HEADERS = ["分组", "字母数 n", "正确", "互换", "断开", "错接", "看不清（不计入）", "字母正确率", "整段全对"]


def _identity_rows(groups: dict[str, dict]) -> list[list[str]]:
    rows = []
    for key, b in groups.items():
        c = b["counts"]
        rows.append([key, str(b["n_letters"]), str(c["correct"]), str(c["wrong"]), str(c["unresolved"]), str(c["unclear"]), stats.fmt_rate(b["lenient"]), stats.fmt_rate(b["strict"]), stats.fmt_rate(b["coverage"]), stats.fmt_rate(b["question_strict"])])
    return rows


IDENTITY_HEADERS = ["分组", "字母数 n", "一致", "不一致", "未定", "看不清（不计入）", "宽口径正确率", "严口径正确率", "覆盖率", "整段全对（严）"]


def render_md(result: dict) -> str:
    meta, inputs = result["meta"], result["inputs"]
    lines = ["# 追踪正确率（metrics）", ""]
    if meta["provisional"]:
        lines += [f"> **暂定结果**：本次包含非人工来源 {', '.join(meta['provisional_sources'])}，这些答案没有经过人工确认，数字只作参考，不是金标准。所有表里来源不是 human 的行都应按暂定对待。", ""]
    else:
        lines += ["> 金标准：只用人工确认（source = human）的答案。", ""]
    span = meta.get("time_range")
    if span:
        lines += [f"> 时间段：{span['text']}（从窗口开头算起；只算完全落在这段里的题）。段内 {span['questions']} 题，按来源：{span['by_source']}。", ""]
    lines += ["## 输入", "",
              f"- 题目数（题库）：{inputs['questions_in_key']}；本次使用：{inputs['questions_used']}（按来源：{inputs['used_by_source']}）",
              f"- 被来源过滤排除：{inputs['excluded_by_source']}；没有答案的题：{inputs['no_gold']}",
              f"- 字母数：{meta['n_letters']}；缺字母的答案：{inputs['missing_letters']}；答案里多出的字母：{inputs['extra_letters']}；答案取值不合法：{len(inputs['invalid_gold'])}",
              f"- 场景表：{'有' if meta['scenes'] else '无'}；身份层（identity_window.csv）：{'有' if meta['identity'] else '无'}", ""]
    tracker = result["tracker"]
    lines += ["## 一、跟踪器（视觉轨迹的连续性）", "",
              "只统计接触类（contact）事件。断轨类（gap）里开头和结尾是不同的轨迹，跟踪器按定义都是“断开”，没有信息量，所以断轨类只报身份层（第二节）。", "",
              "字母正确率 = 正确 /（正确 + 互换 + 断开 + 错接）；“看不清”（金标准 unclear）单独计数，不进分母。括号里是 正确数/n，方括号后是 95% Clopper–Pearson 区间。", "",
              "### 总体", "", _table(TRACKER_HEADERS, _tracker_rows({"全部接触类": tracker["overall"]})), ""]
    shares = tracker["overall"]["error_shares"]
    lines += ["错误类型占比（占字母数）：互换 " + stats.fmt_rate(shares["swap"]) + "；断开 " + stats.fmt_rate(shares["broken"]) + "；错接 " + stats.fmt_rate(shares["false_continue"]), ""]
    gap = tracker["by_kind"]["gap"]
    lines += ["### 按事件类型", "", _table(TRACKER_HEADERS, _tracker_rows({"contact": tracker["by_kind"]["contact"]})), "",
              f"断轨（gap）：{gap['n_questions']} 题 / {gap['n_letters']} 个字母，跟踪器按定义是“断开”，不计分，只看身份层。", ""]
    if "by_scene" in tracker:
        lines += ["### 按场景", "", _table(TRACKER_HEADERS, _tracker_rows(tracker["by_scene"])), ""]
    lines += ["### 按组大小（题里的字母数）", "", _table(TRACKER_HEADERS, _tracker_rows(tracker["by_group_size"])), ""]
    if "by_source" in tracker:
        lines += ["### 按答案来源（非 human 的是暂定）", "", _table(TRACKER_HEADERS, _tracker_rows({(k + "（暂定）" if v["provisional"] else k): v for k, v in tracker["by_source"].items()})), ""]
    ident = result["identity"]
    lines += ["## 二、身份层（每帧的 RFID 身份标签）", ""]
    if not ident["available"]:
        lines += ["没有提供 identity_window.csv，未计算身份层。", ""]
        return "\n".join(lines) + "\n"
    lines += ["宽口径 = 一致 /（一致 + 不一致）；严口径 = 一致 /（一致 + 不一致 + 未定）；覆盖率 =（一致 + 不一致）/ 全部可计分字母。“未定”指开头或结尾的身份不是已知卡号（unknown 或缺行）。", "",
              "### 总体", "", _table(IDENTITY_HEADERS, _identity_rows({"全部": ident["overall"]})), ""]
    reasons = ident["overall"]["unresolved_reasons"]
    if reasons:
        lines += ["未定的原因：" + "；".join(f"{k}: {v}" for k, v in sorted(reasons.items())), ""]
    lines += ["### 按事件类型", "", _table(IDENTITY_HEADERS, _identity_rows(ident["by_kind"])), ""]
    if "by_scene" in ident:
        lines += ["### 按场景", "", _table(IDENTITY_HEADERS, _identity_rows(ident["by_scene"])), ""]
    lines += ["### 按组大小（题里的字母数）", "", _table(IDENTITY_HEADERS, _identity_rows(ident["by_group_size"])), ""]
    if "by_source" in ident:
        lines += ["### 按答案来源（非 human 的是暂定）", "", _table(IDENTITY_HEADERS, _identity_rows({(k + "（暂定）" if v["provisional"] else k): v for k, v in ident["by_source"].items()})), ""]
    lines += ["## 三、断轨（gap）题的身份层", "", "断轨题只看身份层：", "", _table(IDENTITY_HEADERS, _identity_rows({"gap": ident["by_kind"]["gap"]} if "gap" in ident["by_kind"] else {})), ""]
    return "\n".join(lines) + "\n"


def letters_csv(letters: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=LETTER_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for record in letters:
        writer.writerow({k: record.get(k, "") for k in LETTER_COLUMNS})
    return buffer.getvalue()


def parse_sources(text: str) -> list[str]:
    sources = [s.strip() for s in text.split(",") if s.strip()]
    if not sources:
        raise SystemExit("--sources is empty")
    return sources


def time_filter(questions: list[dict], meta: dict, answers: dict, frames_csv: Path | None, start: str | None, stop: str | None) -> tuple[list[dict], dict]:
    """Only the questions entirely inside [start, stop] (seconds from the window's first frame, or m:ss); what was used."""
    from . import coverage

    times = coverage.frame_times(frames_csv)
    spans = coverage.question_times(questions, meta, times)
    lo = coverage.parse_time(start) if start else 0.0
    hi = coverage.parse_time(stop) if stop else max((s[1] for s in spans.values()), default=0.0)
    if hi <= lo:
        raise SystemExit(f"error: --to ({hi:g} s) must be after --from ({lo:g} s)")
    kept = [q for q in questions if lo <= spans[q["id"]][0] and spans[q["id"]][1] <= hi]
    by_source = Counter((answers.get(q["id"]) or {}).get("source", "none") for q in kept)
    return kept, {"from": lo, "to": hi, "text": f"{coverage.mmss(lo)}–{coverage.mmss(hi)}", "questions": len(kept), "by_source": dict(sorted(by_source.items())),
                  "times": "frame times" if times else "30 fps"}


def run(args: argparse.Namespace) -> int:
    questions_doc = read_json(args.questions)
    questions = questions_doc["questions"] if isinstance(questions_doc, dict) else questions_doc
    answers = read_json(args.gold)["answers"]
    span = None
    time_from, time_to = getattr(args, "time_from", None), getattr(args, "time_to", None)   # scripts build their own Namespace
    if time_from or time_to:
        from . import coverage

        frames = getattr(args, "frames", None) or coverage.default_frames(args.questions)
        questions, span = time_filter(questions, questions_doc.get("meta", {}) if isinstance(questions_doc, dict) else {}, answers, frames, time_from, time_to)
    scenes = read_json(args.scenes) if args.scenes else None
    identity = IdentityIndex.read(Path(args.identity)) if args.identity else None
    sources = parse_sources(args.sources)
    out = new_dir(Path(args.out))
    result, letters = compute(questions, answers, sources, scenes, identity)
    result["meta"]["questions_meta"] = questions_doc.get("meta") if isinstance(questions_doc, dict) else None
    if span is not None:
        result["meta"]["time_range"] = span
        print(f"time range {span['text']}: {span['questions']} questions, by source {span['by_source']}")
    write_json(out / "metrics.json", result, indent=2, ensure_ascii=False)
    write_atomic(out / "metrics.md", render_md(result))
    write_atomic(out / "letters.csv", letters_csv(letters))
    overall = result["tracker"]["overall"]
    print(f"{'PROVISIONAL ' if result['meta']['provisional'] else ''}tracker letter accuracy (contact): {stats.fmt_rate(overall['letter_accuracy'])}")
    if identity is not None:
        ident = result["identity"]["overall"]
        print(f"identity lenient {stats.fmt_rate(ident['lenient'])}; strict {stats.fmt_rate(ident['strict'])}; coverage {stats.fmt_rate(ident['coverage'])}")
    print(f"wrote {out}")
    return 0


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--questions", required=True, type=Path, help="questions_key.json")
    parser.add_argument("--gold", required=True, type=Path, help="gold.json")
    parser.add_argument("--scenes", type=Path, help="scenes.json (adds the by-scene breakdown)")
    parser.add_argument("--identity", type=Path, help="identity_window.csv: frame_id, track_id, mouse_id (adds the identity layer)")
    parser.add_argument("--sources", default=HUMAN, help="comma separated answer sources to include (default: human; anything else, rfid too, is provisional)")
    parser.add_argument("--from", dest="time_from", help="only questions starting at or after this time: seconds from the window's start, or m:ss")
    parser.add_argument("--to", dest="time_to", help="only questions ending at or before this time: seconds or m:ss")
    parser.add_argument("--frames", type=Path, help="frames_window.csv for --from/--to (default: ../segments/frames_window.csv next to --questions; else 30 fps)")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.set_defaults(func=run)


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("metrics", help="tracking accuracy (tracker and identity layer) against the gold answers", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run this step alone: `python -m idgold.metrics --questions ...` (same arguments as `idgold metrics`)."""
    parser = argparse.ArgumentParser(prog="idgold metrics")
    _add_arguments(parser)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
