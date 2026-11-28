import json
import math

import pytest

from idgold import blind, stats


def make_gold(n_food=60, n_maze=30, n_hide=10, unclear_only=3, other_source=2):
    answers, scenes = {}, {}
    k = 0

    def add(scene, kind="contact", source="human", mapping=None):
        nonlocal k
        k += 1
        qid = f"Q{k:04d}"
        answers[qid] = {"map": mapping or {"A": "1", "B": "2"}, "source": source}
        scenes[qid] = {"kind": kind, "scene": scene}
        return qid

    for _ in range(n_food):
        add("food")
    for _ in range(n_maze):
        add("maze")
    for _ in range(n_hide):
        add("hide", kind="gap")
    for _ in range(unclear_only):
        add("food", mapping={"A": "unclear"})
    for _ in range(other_source):
        add("food", source="model_first_pass")
    return answers, scenes


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------------------------------------

def test_allocate_proportional_with_minimum_one():
    assert blind.allocate({"a": 60, "b": 30, "c": 10}, 10) == {"a": 6, "b": 3, "c": 1}
    alloc = blind.allocate({"a": 900, "b": 90, "c": 5, "d": 5}, 20)
    assert sum(alloc.values()) == 20 and alloc["c"] >= 1 and alloc["d"] >= 1 and alloc["a"] > alloc["b"]
    alloc = blind.allocate({"a": 98, "b": 1, "c": 1}, 10)
    assert alloc == {"a": 8, "b": 1, "c": 1}
    # fewer draws than strata: no minimum, largest strata first
    alloc = blind.allocate({"a": 50, "b": 30, "c": 20}, 2)
    assert sum(alloc.values()) == 2 and alloc["c"] == 0
    # never more than the stratum holds; everything is drawn when n >= population
    assert blind.allocate({"a": 3, "b": 100}, 50)["a"] <= 3
    assert blind.allocate({"a": 3, "b": 4}, 50) == {"a": 3, "b": 4}
    assert blind.allocate({"a": 1, "b": 1, "c": 8}, 3) == {"a": 1, "b": 1, "c": 1}
    assert blind.allocate({}, 5) == {} and blind.allocate({"a": 5}, 0) == {"a": 0}


def test_sample_is_reproducible_stratified_and_weighted(tmp_path):
    answers, scenes = make_gold()
    gold = write(tmp_path / "gold.json", {"meta": {}, "answers": answers})
    scn = write(tmp_path / "scenes.json", scenes)
    out1, out2, out3 = (tmp_path / n for n in ("s1.json", "s2.json", "s3.json"))
    base = ["sample", "--gold", str(gold), "--scenes", str(scn), "--n", "20"]
    assert blind.main(base + ["--seed", "1", "--out", str(out1)]) == 0
    assert blind.main(base + ["--seed", "1", "--out", str(out2)]) == 0
    assert blind.main(base + ["--seed", "2", "--out", str(out3)]) == 0
    s1, s2, s3 = (json.loads(p.read_text(encoding="utf-8")) for p in (out1, out2, out3))
    assert s1 == s2 and s1["ids"] != s3["ids"]
    assert s1["ids"] == sorted(s1["ids"]) and len(set(s1["ids"])) == 20
    assert s1["meta"]["population"] == 100 and s1["meta"]["left_out"] == {"all_unclear_or_empty": 3, "other_source": 2}
    assert s1["meta"]["provisional"] is False
    assert {k: v["population"] for k, v in s1["strata"].items()} == {"food": 60, "maze": 30, "hide": 10}
    assert {k: v["n"] for k, v in s1["strata"].items()} == {"food": 12, "maze": 6, "hide": 2}
    assert s1["strata"]["food"]["item_weight"] == pytest.approx(5.0) and s1["strata"]["food"]["share"] == pytest.approx(0.6)
    by_id = {i["id"]: i for i in s1["items"]}
    assert all(scenes[q]["scene"] == by_id[q]["stratum"] for q in s1["ids"])
    assert not any(answers[q]["source"] != "human" or answers[q]["map"] == {"A": "unclear"} for q in s1["ids"])


def test_sample_by_kind_none_and_sources(tmp_path):
    answers, scenes = make_gold()
    gold = write(tmp_path / "gold.json", {"meta": {}, "answers": answers})
    scn = write(tmp_path / "scenes.json", scenes)
    out = tmp_path / "kind.json"
    blind.main(["sample", "--gold", str(gold), "--scenes", str(scn), "--n", "10", "--strata", "kind", "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data["strata"]) == {"contact", "gap"} and data["strata"]["gap"]["population"] == 10 and data["strata"]["gap"]["n"] == 1
    out = tmp_path / "none.json"
    blind.main(["sample", "--gold", str(gold), "--n", "5", "--strata", "none", "--sources", "human,model_first_pass", "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["strata"]["all"]["population"] == 102 and data["meta"]["provisional"] is True
    key = write(tmp_path / "questions_key.json", {"questions": [{"id": q, "kind": "gap" if q.endswith("1") else "contact"} for q in answers]})
    out = tmp_path / "kind_key.json"
    blind.main(["sample", "--gold", str(gold), "--questions", str(key), "--n", "10", "--strata", "kind", "--out", str(out)])
    assert set(json.loads(out.read_text(encoding="utf-8"))["strata"]) == {"contact", "gap"}
    with pytest.raises(SystemExit):
        blind.main(["sample", "--gold", str(gold), "--n", "10", "--strata", "scene", "--out", str(tmp_path / "x.json")])   # no scenes
    with pytest.raises(FileExistsError):
        blind.main(["sample", "--gold", str(gold), "--n", "5", "--strata", "none", "--out", str(out)])                       # never overwritten


def test_sample_writes_page_file_and_refuses_to_overwrite(tmp_path):
    answers, scenes = make_gold()
    gold = write(tmp_path / "gold.json", {"meta": {}, "answers": answers})
    scn = write(tmp_path / "scenes.json", scenes)
    page = tmp_path / "page"
    page.mkdir()
    args = ["sample", "--gold", str(gold), "--scenes", str(scn), "--n", "7", "--seed", "3", "--page", str(page)]
    blind.main(args + ["--out", str(tmp_path / "sample.json")])
    text = (page / "blind.js").read_text(encoding="utf-8")
    sample = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    assert text.startswith("window.GOLD_BLIND = ") and text.rstrip().endswith(";")
    assert json.loads(text[text.index("{"): text.rindex("}") + 1]) == {"ids": sample["ids"]}
    with pytest.raises(FileExistsError):
        blind.main(args + ["--out", str(tmp_path / "other.json")])           # blind.js exists
    assert not (tmp_path / "other.json").exists()                              # nothing half written
    with pytest.raises(SystemExit):
        blind.main(["sample", "--gold", str(gold), "--scenes", str(scn), "--n", "7", "--page", str(tmp_path / "nope"), "--out", str(tmp_path / "o2.json")])


# ---------------------------------------------------------------------------------------------------------------------

def sample_doc(ids_by_stratum, population):
    items = [{"id": q, "stratum": s, "weight": None} for s, ids in ids_by_stratum.items() for q in ids]
    strata = {s: {"population": population[s], "n": len(ids), "share": None, "item_weight": None} for s, ids in ids_by_stratum.items()}
    return {"meta": {"seed": 1, "strata_by": "scene", "sources": ["human"], "provisional": False}, "strata": strata, "ids": [i["id"] for i in items], "items": items}


def snapshot(answers, confirmed=True):
    return {"key": "gold_blind_x", "savedAt": "2026-11-20T00:00:00Z", "state": {"index": 0, "filter": "all", "answers": {q: {"map": m, "ms": 1000, "confirmed": confirmed, "changed": False, "verdict": "right" if confirmed else "wrong"} for q, m in answers.items()}}}


def test_weighted_ratio_matches_hand_calculation():
    strata = {"a": {"N": 100, "units": [(1, 1)] * 2 + [(0, 1)] * 8}, "b": {"N": 50, "units": [(1, 1)] + [(0, 1)] * 4}}
    est = blind.weighted_ratio(strata)
    assert est["estimate"] == pytest.approx(0.2)
    # var = sum N^2 (1 - n/N) s^2 / n ;  s^2 = n p (1 - p) / (n - 1)
    var = 100**2 * 0.9 * (10 * 0.2 * 0.8 / 9) / 10 + 50**2 * 0.9 * (5 * 0.2 * 0.8 / 4) / 5
    assert est["se"] == pytest.approx(math.sqrt(var) / 150)
    assert est["population_covered"] == 1.0
    # different rates per stratum are weighted by population size, not by sample size
    est = blind.weighted_ratio({"a": {"N": 900, "units": [(0, 1)] * 10}, "b": {"N": 100, "units": [(1, 1)] * 5 + [(0, 1)] * 5}})
    assert est["estimate"] == pytest.approx(100 * 0.5 / 1000)
    # a stratum without answers is left out and reported
    est = blind.weighted_ratio({"a": {"N": 90, "units": [(1, 1), (0, 1)]}, "b": {"N": 10, "units": []}})
    assert est["estimate"] == pytest.approx(0.5) and est["population_covered"] == pytest.approx(0.9)
    assert blind.weighted_ratio({"a": {"N": 5, "units": []}})["estimate"] is None
    assert blind.weighted_ratio({"a": {"N": 5, "units": [(0, 1)]}})["strata_without_variance"] == 1


def test_residual_compares_confirmed_answers_only(tmp_path):
    gold = {f"Q{i:04d}": {"map": {"A": "1", "B": "2", "C": "unclear"}, "source": "human"} for i in range(1, 11)}
    gold["Q0004"]["map"] = {"A": "gone", "B": "2", "C": "1"}
    sample = sample_doc({"food": [f"Q{i:04d}" for i in range(1, 7)], "maze": [f"Q{i:04d}" for i in range(7, 11)]}, {"food": 60, "maze": 40})
    agree = {"A": "1", "B": "2", "C": "3"}                      # C is unclear in the gold: not compared
    answers = {f"Q{i:04d}": dict(agree) for i in range(1, 11)}
    answers["Q0002"] = {"A": "2", "B": "1", "C": "unclear"}     # two letters differ
    answers["Q0004"] = {"A": "gone", "B": "1", "C": "1"}        # one differs
    answers["Q0009"] = {"A": "1", "B": "unclear", "C": "1"}     # B unclear in the blind answer: excluded
    doc = snapshot(answers)
    doc["state"]["answers"]["Q0010"]["confirmed"] = False        # not confirmed: not answered
    del doc["state"]["answers"]["Q0008"]                          # never answered
    doc["state"]["answers"]["Q9999"] = {"map": {"A": "1"}, "confirmed": True}   # not in the sample
    result, rows = blind.residual(sample, gold, doc, None)
    smp = result["sample"]
    assert smp["n_answered"] == 8 and smp["n_compared_questions"] == 8 and smp["unanswered"] == ["Q0008", "Q0010"]
    assert smp["blind_records_ignored_not_confirmed"] == 1 and smp["blind_records_not_in_sample"] == ["Q9999"]
    # compared letters: Q1,3,5,6,7 -> A,B (10); Q2 -> A,B (2); Q4 -> A,B,C (3); Q9 -> A (1) = 16, of which Q2.A, Q2.B and Q4.B differ
    # excluded as unclear: C in Q1,3,5,6,7 (5), Q2.C (1), Q9.B and Q9.C (2) = 8
    letters = result["letters"]["disagreement"]
    assert (letters["x"], letters["n"]) == (3, 16)
    assert smp["letters_excluded_unclear"] == 8 and smp["letters_blind_missing"] == 0
    questions = result["questions"]["disagreement"]
    assert (questions["x"], questions["n"]) == (2, 8)
    assert result["disagreeing_questions"] == ["Q0002", "Q0004"]
    by_stratum = result["questions"]["by_stratum"]
    assert (by_stratum["food"]["x"], by_stratum["food"]["questions"]) == (2, 6) and (by_stratum["maze"]["x"], by_stratum["maze"]["questions"]) == (0, 2)
    assert by_stratum["food"]["population"] == 60 and by_stratum["food"]["sampled"] == 6
    # weighted by the population of each stratum: (60 * 2/6 + 40 * 0/2) / 100
    assert result["questions"]["weighted"]["estimate"] == pytest.approx(0.2)
    # letters: ratio estimator, food 60/6 per question: disagreeing letters 3 of 2+2+... compared; maze none
    assert result["letters"]["weighted"]["estimate"] == pytest.approx((10 * 3) / (10 * 13 + 20 * 3))
    assert result["residual"] == {"available": False, "pending": ["Q0002", "Q0004"], "note": result["residual"]["note"]}
    statuses = {(r["qid"], r["letter"]): r["status"] for r in rows}
    assert statuses[("Q0002", "A")] == "disagree" and statuses[("Q0002", "C")] == "excluded_unclear"
    assert statuses[("Q0009", "B")] == "excluded_unclear" and statuses[("Q0001", "A")] == "agree"
    assert ("Q0008", "A") not in statuses


def test_residual_letter_counts_exact():
    gold = {"Q0001": {"map": {"A": "1", "B": "2", "C": "unclear"}, "source": "human"},
            "Q0002": {"map": {"A": "gone", "B": "1"}, "source": "human"}}
    sample = sample_doc({"s": ["Q0001", "Q0002"]}, {"s": 2})
    doc = snapshot({"Q0001": {"A": "1", "B": "1", "C": "2"}, "Q0002": {"A": "unclear", "B": "1"}})
    result, rows = blind.residual(sample, gold, doc, None)
    assert result["letters"]["disagreement"]["x"] == 1 and result["letters"]["disagreement"]["n"] == 3     # A ok, B differs; C and Q0002.A excluded; Q0002.B ok
    assert result["sample"]["letters_excluded_unclear"] == 2
    assert result["questions"]["disagreement"]["x"] == 1 and result["questions"]["disagreement"]["n"] == 2
    exported = {"meta": {}, "exportedAt": "x", "answers": {"Q0001": {"map": {"A": "1", "B": "1", "C": "2"}, "verdict": "right"}, "Q0002": {"map": {"A": "1"}, "verdict": "wrong"}}}
    result, _ = blind.residual(sample, gold, exported, None)
    assert result["sample"]["n_answered"] == 1 and result["sample"]["blind_records_ignored_not_confirmed"] == 1


def test_residual_with_adjudication_and_zero_error_bound():
    ids = [f"Q{i:04d}" for i in range(1, 101)]
    gold = {q: {"map": {"A": "1", "B": "2"}, "source": "human"} for q in ids}
    sample = sample_doc({"all": ids}, {"all": 400})
    doc = snapshot({q: {"A": "1", "B": "2"} for q in ids})
    result, _ = blind.residual(sample, gold, doc, {})
    res = result["residual"]
    assert res["available"] and res["n"] == 100 and res["gold_wrong"] == 0
    assert res["rate"]["hi"] == pytest.approx(0.0362, abs=5e-5)
    assert res["zero_error_upper_bound"]["rule_of_three"] == pytest.approx(0.03)
    assert "3.00%" in res["zero_error_upper_bound"]["text"] and "3.62%" in res["zero_error_upper_bound"]["text"]
    assert result["questions"]["disagreement"]["x"] == 0

    # five disagreements: the third party finds the gold wrong in 3, right in 1, and one is still pending
    answers = {q: {"A": "1", "B": "2"} for q in ids}
    for q in ids[:5]:
        answers[q] = {"A": "2", "B": "1"}
    doc = snapshot(answers)
    adjudication = {ids[0]: {"gold_wrong": True, "note": "tracker box swapped"}, ids[1]: {"gold_wrong": True}, ids[2]: {"gold_wrong": True},
                    ids[3]: {"gold_wrong": False, "note": "blind answer was wrong"}, "Q9999": {"gold_wrong": True}}
    result, _ = blind.residual(sample, gold, doc, adjudication)
    res = result["residual"]
    assert (res["n"], res["gold_wrong"]) == (100, 3)
    assert res["pending"] == [ids[4]] and res["judged_gold_right"] == [ids[3]] and res["adjudication_not_used"] == ["Q9999"]
    low, high = stats.clopper_pearson(3, 100)
    assert res["rate"]["rate"] == 0.03 and res["rate"]["lo"] == pytest.approx(low) and res["rate"]["hi"] == pytest.approx(high)
    assert res["if_all_pending_were_gold_errors"]["x"] == 4
    assert res["notes"][ids[0]] == "tracker box swapped"
    assert "zero_error_upper_bound" not in res
    assert res["weighted"]["estimate"] == pytest.approx(0.03)                  # a single stratum

    md = blind.render_md(result)
    assert "残余错误率" in md and ids[4] in md and "3 / 100" in md


def test_residual_cli_writes_outputs(tmp_path):
    ids = [f"Q{i:04d}" for i in range(1, 21)]
    gold = write(tmp_path / "gold.json", {"meta": {}, "answers": {q: {"map": {"A": "1"}, "source": "human"} for q in ids}})
    sample = write(tmp_path / "sample.json", sample_doc({"x": ids[:10], "y": ids[10:]}, {"x": 50, "y": 50}))
    state = write(tmp_path / "blind_state.json", snapshot({q: {"A": "1" if q != ids[3] else "2"} for q in ids}))
    adj = write(tmp_path / "adj.json", {ids[3]: {"gold_wrong": False, "note": "blind slip"}})
    out = tmp_path / "residual"
    argv = ["residual", "--sample", str(sample), "--gold", str(gold), "--blind", str(state), "--adjudication", str(adj), "--out", str(out)]
    assert blind.main(argv) == 0
    data = json.loads((out / "residual.json").read_text(encoding="utf-8"))
    assert data["questions"]["disagreement"]["x"] == 1 and data["residual"]["gold_wrong"] == 0 and data["residual"]["n"] == 20
    assert (out / "residual.md").read_text(encoding="utf-8").startswith("# 盲答残余错误率")
    rows = (out / "comparison.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "qid,stratum,letter,gold,blind,status" and len(rows) == 21
    with pytest.raises(FileExistsError):
        blind.main(argv)


def test_registers_in_cli_parser():
    import argparse

    parser = argparse.ArgumentParser()
    blind.add_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["blind", "sample", "--gold", "g.json", "--n", "10", "--out", "s.json"])
    assert args.func is blind.run_sample and args.strata == "scene" and args.seed == 1 and args.sources == "human"
    args = parser.parse_args(["blind", "residual", "--sample", "s.json", "--gold", "g.json", "--blind", "b.json", "--out", "o"])
    assert args.func is blind.run_residual and args.adjudication is None
