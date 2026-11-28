"""Read-only support for results of the retired model-review round (colour verification).

The gold flow no longer runs a model review (first pass + human check of everything). Review results that
already exist can still be merged into a page so that earlier progress and merged answers are reproduced
exactly. Nothing here calls a model.

verify file: {"answers": {qid: {letter: {"verdict": "ok|wrong|unclear", "answer": ...}}},
              "details": {qid: {"confidence": ..., "note": ...}}}
"""
from __future__ import annotations


def proposal(question: dict, verify: dict | None) -> dict | None:
    """Best current answer: the reviewer's correction, otherwise the first-pass answer."""
    if "model" not in question:
        return None
    first = question["model"]["map"]
    if verify is None:
        return dict(first)
    result = {}
    for letter, value in first.items():
        check = verify["map"].get(letter)
        result[letter] = check["answer"] if check and check["verdict"] == "wrong" else value
    # A kept first-pass number can collide with a correction: the correction wins.
    corrected = {v for k, v in result.items() if verify["map"].get(k, {}).get("verdict") == "wrong" and v not in ("gone", "unclear")}
    for letter, value in result.items():
        if verify["map"].get(letter, {}).get("verdict") != "wrong" and value in corrected:
            result[letter] = "unclear"
    return result


def unsure_letters(question: dict) -> list[str]:
    """Letters with no usable answer after both rounds."""
    letters = [item["label"] for item in question["in"]]
    if "model" not in question or "verify" not in question:
        return letters
    result = []
    for letter in letters:
        check = question["verify"]["map"][letter]
        if check["verdict"] == "unclear" or check["answer"] == "unclear" or question["proposal"][letter] == "unclear":
            result.append(letter)
    return result


def add_review(question: dict, verified: dict) -> None:
    """Attach a review result to one page question (flags, verify, proposal), as the old page builder did."""
    qid = question["id"]
    verify = None
    if qid in verified["answers"]:
        verify = {"map": verified["answers"][qid], "note": verified["details"][qid]["note"], "confidence": verified["details"][qid]["confidence"]}
        verdicts = [item["verdict"] for item in verify["map"].values()]
        question["flags"].append("verify_wrong" if "wrong" in verdicts else "verify_unclear" if "unclear" in verdicts else "verify_ok")
        question["verify"] = verify
    elif "model" in question:
        question["flags"].append("no_verify")
    best = proposal(question, verify)
    if best is not None:
        question["proposal"] = best
