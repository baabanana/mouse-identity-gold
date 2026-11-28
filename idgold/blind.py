"""Residual error of the gold answers from a blind re-answer sample (plan section 7).

`idgold blind sample`   draws a stratified random sample of the confirmed questions (fixed seed, list stored) and,
                        with --page, writes `blind.js` for the check page's blind mode.
`idgold blind residual` compares the blind answers (a progress snapshot of the blind page) with the gold answers, and
                        with an adjudication file turns the disagreements into a residual gold error rate with a
                        Clopper-Pearson interval and a stratified-weighted estimate.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import stats
from .fileio import new_dir, read_json, write_atomic, write_js, write_json

HUMAN = "human"
SPECIAL = {"gone", "unclear"}
STRATA_BY = ("scene", "kind", "none")


# ---------------------------------------------------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------------------------------------------------

def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation of n draws to strata (largest remainder), at least 1 per stratum when n allows, never above the stratum size."""
    total = sum(sizes.values())
    names = sorted(sizes)
    n = min(n, total)
    if n <= 0 or not names:
        return {k: 0 for k in names}
    exact = {k: n * sizes[k] / total for k in names}
    alloc = {k: int(math.floor(exact[k])) for k in names}
    for k in sorted(names, key=lambda k: (-(exact[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    if n >= len(names):
        for k in names:
            if alloc[k] == 0:
                donor = max((d for d in names if alloc[d] > 1), key=lambda d: (alloc[d], d), default=None)
                if donor is None:
                    break
                alloc[donor] -= 1
                alloc[k] = 1
    # never above the stratum size: hand the excess to strata that still have room, largest room first
    excess = sum(max(0, alloc[k] - sizes[k]) for k in names)
    for k in names:
        alloc[k] = min(alloc[k], sizes[k])
    while excess > 0:
        room = [k for k in names if alloc[k] < sizes[k]]
        if not room:
            break
        k = max(room, key=lambda k: (sizes[k] - alloc[k], k))
        alloc[k] += 1
        excess -= 1
    return alloc


def population(answers: dict, sources: list[str], strata_by: str, scenes: dict | None, kinds: dict[str, str] | None) -> tuple[dict[str, str], dict]:
    """{qid: stratum} for the questions a sample may be drawn from, and counts of what was left out."""
    allowed = set(sources)
    strata: dict[str, str] = {}
    left_out: Counter = Counter()
    for qid, entry in answers.items():
        if entry.get("source", "none") not in allowed:
            left_out["other_source"] += 1
            continue
        letters = [v for v in entry.get("map", {}).values() if v != "unclear"]
        if not letters:
            left_out["all_unclear_or_empty"] += 1
            continue
        if strata_by == "none":
            strata[qid] = "all"
        elif strata_by == "scene":
            strata[qid] = str((scenes or {}).get(qid, {}).get("scene", "unknown"))
        else:
            strata[qid] = str((scenes or {}).get(qid, {}).get("kind") or (kinds or {}).get(qid) or "unknown")
    return strata, dict(left_out)


def draw_sample(strata: dict[str, str], n: int, seed: int) -> dict:
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for qid, name in strata.items():
        by_stratum[name].append(qid)
    sizes = {k: len(v) for k, v in by_stratum.items()}
    alloc = allocate(sizes, n)
    rng = np.random.default_rng(seed)
    chosen: dict[str, list[str]] = {}
    for name in sorted(by_stratum):
        ids = sorted(by_stratum[name])
        picks = rng.choice(len(ids), size=alloc[name], replace=False) if alloc[name] else []
        chosen[name] = sorted(ids[int(i)] for i in picks)
    total = sum(sizes.values())
    info = {name: {"population": sizes[name], "n": alloc[name], "share": sizes[name] / total if total else None,
                   "item_weight": (sizes[name] / alloc[name]) if alloc[name] else None} for name in sorted(sizes)}
    items = [{"id": qid, "stratum": name, "weight": info[name]["item_weight"]} for name in sorted(chosen) for qid in chosen[name]]
    items.sort(key=lambda x: x["id"])
    return {"strata": info, "ids": [i["id"] for i in items], "items": items, "population": total}


def run_sample(args: argparse.Namespace) -> int:
    answers = read_json(args.gold)["answers"]
    scenes = read_json(args.scenes) if args.scenes else None
    kinds = None
    if args.questions:
        doc = read_json(args.questions)
        kinds = {q["id"]: q["kind"] for q in (doc["questions"] if isinstance(doc, dict) else doc)}
    if args.strata == "scene" and scenes is None:
        raise SystemExit("--strata scene needs --scenes (use --strata none, or --strata kind with --questions)")
    if args.strata == "kind" and scenes is None and kinds is None:
        raise SystemExit("--strata kind needs --scenes or --questions")
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    strata, left_out = population(answers, sources, args.strata, scenes, kinds)
    if not strata:
        raise SystemExit("no eligible questions: check --sources and the gold file")
    out = Path(args.out)
    page_file = Path(args.page) / "blind.js" if args.page else None
    if out.exists():
        raise FileExistsError(f"{out} already exists; results are never overwritten")
    if page_file is not None:
        if not Path(args.page).is_dir():
            raise SystemExit(f"{args.page} is not a directory")
        if page_file.exists():
            raise FileExistsError(f"{page_file} already exists; results are never overwritten")
    drawn = draw_sample(strata, args.n, args.seed)
    result = {"meta": {"seed": args.seed, "n_requested": args.n, "n": len(drawn["ids"]), "strata_by": args.strata, "sources": sources, "provisional": any(s != HUMAN for s in sources),
                       "population": drawn["population"], "left_out": left_out,
                       "note": "all-unclear questions are left out of the population: nothing to compare"},
              "strata": drawn["strata"], "ids": drawn["ids"], "items": drawn["items"]}
    write_json(out, result, indent=1, ensure_ascii=False)
    if page_file is not None:
        write_js(page_file, "GOLD_BLIND", {"ids": drawn["ids"]})
    print(f"sampled {len(drawn['ids'])} of {drawn['population']} questions in {len(drawn['strata'])} strata; wrote {out}" + (f" and {page_file}" if page_file else ""))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# residual error
# ---------------------------------------------------------------------------------------------------------------------

def confirmed_answers(doc: dict) -> tuple[dict[str, dict], int]:
    """Blind answers that count: a progress snapshot's confirmed records (or exported records with verdict right). Returns (map, ignored)."""
    snapshot = "state" in doc
    records = doc["state"].get("answers", {}) if snapshot else doc.get("answers", doc)
    out, ignored = {}, 0
    for qid, record in records.items():
        counts = isinstance(record, dict) and (record.get("confirmed") is True if snapshot else record.get("verdict") == "right")
        if counts and isinstance(record.get("map"), dict):
            out[qid] = {str(k): str(v) for k, v in record["map"].items()}
        else:
            ignored += 1
    return out, ignored


def weighted_ratio(strata: dict[str, dict]) -> dict:
    """Stratified ratio estimate  R = sum_h w_h * sum(num) / sum_h w_h * sum(den)  with w_h = N_h / n_h.

    `strata[name] = {"N": population size, "units": [(num, den), ...]}`. The standard error is the linearised one with the
    finite population correction; strata with fewer than two units cannot give a variance and are counted.
    """
    num_total = den_total = 0.0
    used, missing_variance = [], 0
    for name, s in sorted(strata.items()):
        units = s["units"]
        if not units:
            continue
        w = s["N"] / len(units)
        num_total += w * sum(u[0] for u in units)
        den_total += w * sum(u[1] for u in units)
        used.append((name, s))
    if den_total <= 0:
        return {"estimate": None, "se": None, "lo": None, "hi": None, "strata_used": 0, "population_covered": 0.0}
    estimate = num_total / den_total
    variance = 0.0
    for name, s in used:
        units = s["units"]
        n_h = len(units)
        if n_h < 2:
            missing_variance += 1
            continue
        z = np.array([u[0] - estimate * u[1] for u in units], dtype=float)
        fpc = max(0.0, 1.0 - n_h / s["N"])
        variance += s["N"] ** 2 * fpc * float(z.var(ddof=1)) / n_h
    se = math.sqrt(variance) / den_total
    lo, hi = max(0.0, estimate - 1.96 * se), min(1.0, estimate + 1.96 * se)
    total_pop = sum(s["N"] for s in strata.values())
    return {"estimate": estimate, "se": se, "lo": lo, "hi": hi, "strata_used": len(used), "strata_without_variance": missing_variance,
            "population_covered": (sum(s["N"] for _, s in used) / total_pop) if total_pop else None,
            "note": "approximate (normal) interval from the linearised variance; not reliable with few disagreements or strata with n < 2: use the exact interval of the pooled rate"}


def compare(sample: dict, gold: dict, blind: dict[str, dict]) -> tuple[list[dict], dict]:
    """Per-letter rows and per-question summaries for the sampled questions."""
    rows: list[dict] = []
    per_question: dict[str, dict] = {}
    for item in sample["items"]:
        qid, stratum = item["id"], item["stratum"]
        entry = gold.get(qid)
        answer = blind.get(qid)
        if entry is None or answer is None:
            per_question[qid] = {"stratum": stratum, "status": "no_gold" if entry is None else "unanswered", "compared": 0, "disagree": 0}
            continue
        compared = disagree = 0
        for letter, g in sorted(entry["map"].items()):
            b = answer.get(letter)
            if g == "unclear" or b == "unclear":
                status = "excluded_unclear"
            elif b is None:
                status = "blind_missing"
            else:
                status = "agree" if b == g else "disagree"
                compared += 1
                disagree += status == "disagree"
            rows.append({"qid": qid, "stratum": stratum, "letter": letter, "gold": g, "blind": "" if b is None else b, "status": status})
        per_question[qid] = {"stratum": stratum, "status": "compared" if compared else "nothing_to_compare", "compared": compared, "disagree": disagree}
    return rows, per_question


def residual(sample: dict, gold: dict, blind_doc: dict, adjudication: dict | None) -> tuple[dict, list[dict]]:
    blind, ignored = confirmed_answers(blind_doc)
    rows, per_question = compare(sample, gold, blind)
    strata_info = sample["strata"]
    compared_q = {qid: p for qid, p in per_question.items() if p["status"] == "compared"}
    letters_n = sum(p["compared"] for p in compared_q.values())
    letters_d = sum(p["disagree"] for p in compared_q.values())
    questions_d = sum(1 for p in compared_q.values() if p["disagree"])

    def by_stratum(unit) -> dict:
        out = {}
        for name, info in strata_info.items():
            qs = [p for p in compared_q.values() if p["stratum"] == name]
            num = sum(unit(p)[0] for p in qs)
            den = sum(unit(p)[1] for p in qs)
            out[name] = {**stats.rate(num, den), "questions": len(qs), "population": info["population"], "sampled": info["n"]}
        return out

    letter_unit = lambda p: (p["disagree"], p["compared"])            # noqa: E731
    question_unit = lambda p: (1 if p["disagree"] else 0, 1)          # noqa: E731

    def weighted(unit) -> dict:
        groups = {name: {"N": info["population"], "units": [unit(p) for p in compared_q.values() if p["stratum"] == name]} for name, info in strata_info.items()}
        return weighted_ratio(groups)

    result: dict[str, Any] = {
        "meta": {"seed": sample["meta"]["seed"], "strata_by": sample["meta"]["strata_by"], "sources": sample["meta"]["sources"], "provisional": sample["meta"].get("provisional", False)},
        "sample": {"n_sampled": len(sample["items"]), "n_answered": sum(1 for p in per_question.values() if p["status"] in ("compared", "nothing_to_compare")),
                   "n_compared_questions": len(compared_q), "unanswered": sorted(q for q, p in per_question.items() if p["status"] == "unanswered"),
                   "nothing_to_compare": sorted(q for q, p in per_question.items() if p["status"] == "nothing_to_compare"), "blind_records_ignored_not_confirmed": ignored,
                   "blind_records_not_in_sample": sorted(set(blind) - {i["id"] for i in sample["items"]}),
                   "letters_excluded_unclear": sum(1 for r in rows if r["status"] == "excluded_unclear"), "letters_blind_missing": sum(1 for r in rows if r["status"] == "blind_missing")},
        "letters": {"disagreement": stats.rate(letters_d, letters_n), "by_stratum": by_stratum(letter_unit), "weighted": weighted(letter_unit)},
        "questions": {"disagreement": stats.rate(questions_d, len(compared_q)), "by_stratum": by_stratum(question_unit), "weighted": weighted(question_unit)},
        "disagreeing_questions": sorted(q for q, p in compared_q.items() if p["disagree"]),
    }
    result["residual"] = adjudicate(result, compared_q, strata_info, adjudication)
    return result, rows


def adjudicate(result: dict, compared_q: dict[str, dict], strata_info: dict, adjudication: dict | None) -> dict:
    disagreeing = set(result["disagreeing_questions"])
    n = len(compared_q)
    if adjudication is None:
        return {"available": False, "pending": sorted(disagreeing), "note": "no adjudication file: the disagreements still have to be judged (who is wrong?)"}
    verdicts = {qid: bool(v["gold_wrong"]) for qid, v in adjudication.items() if isinstance(v, dict) and v.get("gold_wrong") is not None}
    wrong = sorted(q for q in compared_q if verdicts.get(q) is True)
    cleared = sorted(q for q in compared_q if verdicts.get(q) is False)
    pending = sorted(q for q in disagreeing if q not in verdicts)
    unused = sorted(q for q in verdicts if q not in compared_q)
    out: dict[str, Any] = {"available": True, "n": n, "gold_wrong": len(wrong), "gold_wrong_questions": wrong, "judged_gold_right": cleared, "pending": pending, "adjudication_not_used": unused,
                           "rate": stats.rate(len(wrong), n),
                           "notes": {q: adjudication[q].get("note", "") for q in wrong if isinstance(adjudication.get(q), dict)}}
    if not wrong and not pending and n:
        out["zero_error_upper_bound"] = {"exact": out["rate"]["hi"], "rule_of_three": stats.rule_of_three(n), "text": f"no gold error found in {n} questions: the 95% upper bound is {out['rate']['hi'] * 100:.2f}% (about 3/n = {300 / n:.2f}%)"}
    if pending:
        out["if_all_pending_were_gold_errors"] = stats.rate(len(wrong) + len(pending), n)
    units = {name: {"N": info["population"], "units": [(1 if q in wrong else 0, 1) for q, p in compared_q.items() if p["stratum"] == name]} for name, info in strata_info.items()}
    out["weighted"] = weighted_ratio(units)
    out["by_stratum"] = {name: stats.rate(sum(1 for q, p in compared_q.items() if p["stratum"] == name and q in wrong), sum(1 for p in compared_q.values() if p["stratum"] == name)) for name in strata_info}
    out["note"] = "questions on which the blind answer and the gold answer agree count as gold-right (both could in principle be wrong in the same way)"
    return out


def comparison_csv(rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["qid", "stratum", "letter", "gold", "blind", "status"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _w(estimate: dict) -> str:
    if estimate["estimate"] is None:
        return "-"
    text = f"{estimate['estimate'] * 100:.1f}%"
    if estimate["se"]:
        text += f"（近似 95% 区间 {estimate['lo'] * 100:.1f}-{estimate['hi'] * 100:.1f}%）"
    return text


def render_md(result: dict) -> str:
    meta, sample, res = result["meta"], result["sample"], result["residual"]
    lines = ["# 盲答残余错误率（blind residual）", ""]
    if meta["provisional"]:
        lines += [f"> **暂定**：抽样总体包含非人工来源 {', '.join(s for s in meta['sources'] if s != HUMAN)}。", ""]
    lines += ["## 样本", "",
              f"- 抽样 {sample['n_sampled']} 题（种子 {meta['seed']}，按 {meta['strata_by']} 分层）；已作答（已确认）{sample['n_answered']}；可比较 {sample['n_compared_questions']}；未作答 {len(sample['unanswered'])}",
              f"- 只有“已确认”的盲答记录算作答，其他记录 {sample['blind_records_ignored_not_confirmed']} 条被忽略；两边有一方是 unclear 的字母不比较（{sample['letters_excluded_unclear']} 个）；盲答缺字母 {sample['letters_blind_missing']} 个", ""]
    lines += ["## 盲答和金标准的不一致", "", "| 单位 | 不一致 / n | 不一致率（95% Clopper–Pearson） | 分层加权估计 |", "|---|---|---|---|"]
    for key, name in (("letters", "字母"), ("questions", "整题（任一字母不同）")):
        block = result[key]
        lines.append(f"| {name} | {block['disagreement']['x']} / {block['disagreement']['n']} | {stats.fmt_rate(block['disagreement'])} | {_w(block['weighted'])} |")
    lines += ["", "分层加权估计 = Σ N_h·(层内不一致) / Σ N_h·(层内单位数) 的比值估计，N_h 是该层在总体里的题数；括号里的区间是近似的，样本小或不一致很少时不可靠，以上面的精确区间为准。", ""]
    lines += ["### 按层（整题）", "", "| 层 | 总体题数 | 抽样 | 可比较 | 不一致 | 不一致率 |", "|---|---|---|---|---|---|"]
    for name, cell in result["questions"]["by_stratum"].items():
        lines.append(f"| {name} | {cell['population']} | {cell['sampled']} | {cell['questions']} | {cell['x']} | {stats.fmt_rate(cell)} |")
    lines.append("")
    lines += ["## 残余的金标准错误率", ""]
    if not res["available"]:
        lines += [f"没有给裁决文件。待裁决的不一致题（{len(res['pending'])}）：{', '.join(res['pending']) or '无'}", ""]
        return "\n".join(lines) + "\n"
    lines += [f"- 残余错误率 = 金标准错的题数 / n = {res['gold_wrong']} / {res['n']} = {stats.fmt_rate(res['rate'])}",
              f"- 分层加权估计：{_w(res['weighted'])}"]
    if "zero_error_upper_bound" in res:
        lines += [f"- 一个错误都没有：{res['zero_error_upper_bound']['text']}"]
    if res["pending"]:
        lines += [f"- **还有 {len(res['pending'])} 个不一致没有裁决**：{', '.join(res['pending'])}；全部算金标准错时是 {stats.fmt_rate(res['if_all_pending_were_gold_errors'])}（上界）"]
    if res["gold_wrong_questions"]:
        lines += ["- 金标准错的题：" + "；".join(f"{q}（{res['notes'].get(q, '')}）" if res["notes"].get(q) else q for q in res["gold_wrong_questions"])]
    lines += ["", res["note"], ""]
    return "\n".join(lines) + "\n"


def run_residual(args: argparse.Namespace) -> int:
    sample = read_json(args.sample)
    gold = read_json(args.gold)["answers"]
    blind_doc = read_json(args.blind)
    adjudication = read_json(args.adjudication) if args.adjudication else None
    out = new_dir(Path(args.out))
    result, rows = residual(sample, gold, blind_doc, adjudication)
    write_json(out / "residual.json", result, indent=2, ensure_ascii=False)
    write_atomic(out / "residual.md", render_md(result))
    write_atomic(out / "comparison.csv", comparison_csv(rows))
    q = result["questions"]["disagreement"]
    print(f"blind vs gold: {q['x']}/{q['n']} questions disagree ({stats.fmt_rate(q)}); wrote {out}")
    if result["residual"]["available"]:
        print("residual gold error: " + stats.fmt_rate(result["residual"]["rate"]))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------------

def _add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="blind_command", required=True, metavar="<sample|residual>")
    sample = actions.add_parser("sample", help="draw the stratified blind re-answer sample")
    sample.add_argument("--gold", required=True, type=Path, help="gold.json")
    sample.add_argument("--scenes", type=Path, help="scenes.json (strata by scene or kind)")
    sample.add_argument("--questions", type=Path, help="questions_key.json (only to read the kind when --strata kind has no scenes)")
    sample.add_argument("--n", required=True, type=int, help="sample size")
    sample.add_argument("--seed", type=int, default=1)
    sample.add_argument("--strata", choices=STRATA_BY, default="scene", help="stratify by scene (default), kind, or not at all")
    sample.add_argument("--sources", default=HUMAN, help="comma separated answer sources the sample is drawn from (default: human)")
    sample.add_argument("--out", required=True, type=Path, help="sample.json (must not exist)")
    sample.add_argument("--page", type=Path, help="page directory: also write blind.js there (refused if it exists)")
    sample.set_defaults(func=run_sample)
    res = actions.add_parser("residual", help="compare the blind answers with the gold answers and estimate the residual error")
    res.add_argument("--sample", required=True, type=Path, help="sample.json")
    res.add_argument("--gold", required=True, type=Path, help="gold.json")
    res.add_argument("--blind", required=True, type=Path, help="blind_state.json: progress snapshot of the blind page (only confirmed records count)")
    res.add_argument("--adjudication", type=Path, help='{"Q0001": {"gold_wrong": true, "note": "..."}}: who was wrong where the two disagreed')
    res.add_argument("--out", required=True, type=Path, help="new output directory")
    res.set_defaults(func=run_residual)


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser("blind", help="blind re-answer sample and residual error estimate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run this step alone: `python -m idgold.blind sample ...` (same arguments as `idgold blind`)."""
    parser = argparse.ArgumentParser(prog="idgold blind")
    _add_arguments(parser)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
