"""Check progress files: the format shared by the browser snapshot and the file `idgold server` keeps.

Snapshot (see docs/formats.md):

    {"key": "gold_check_<session>_<hour>_seed<seed>", "savedAt": "...", "rev": 3,
     "state": {"index": 0, "filter": "all", "answers": {"Q0001": {"map": {...}, "ms": 0, "confirmed": true, ...}}}}

Several people can check one page at once (docs/0002-multi-annotator.md): the page sends only the questions it
changed, each with the version (`v`) of that question it started from, and `apply_changes` merges them one question
at a time. A record may also carry `v` (version of the question, 0 when missing), `by` (who saved it), `at` (when the
server saved it) and `via` ("import"); a question that was confirmed and then edited without confirming again stays
as a record that is neither confirmed nor wrong, so versions never go back. Every tool reads only confirmed records
and records marked wrong, so all of this is additive.

Everything here is a pure function on plain dicts except `save_snapshot` / `save_answers` / `read_snapshot` /
`legacy_put` / the CLI. Blind-mode progress uses the same format with `"_blind"` appended to the key and lives in its
own file.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from idgold.fileio import read_js, write_atomic

BLIND_SUFFIX = "_blind"


class StateError(ValueError):
    """A progress file cannot be used (wrong format, wrong page, corrupt)."""


class RevConflict(StateError):
    """The file has a newer revision than the writer based its edit on."""

    def __init__(self, current_rev: int, base_rev: int):
        super().__init__(f"state file is at revision {current_rev}, the writer started from {base_rev}")
        self.current_rev = current_rev
        self.base_rev = base_rev


# ---------------------------------------------------------------- keys and meta

def key_for(meta: dict[str, Any], mode: str = "main") -> str:
    """Browser / file key of a page's progress. Same format the old page used; blind mode adds `_blind`."""
    try:
        key = f"gold_check_{meta['session']}_{meta['hour']}_seed{meta['seed']}"
    except KeyError as error:
        raise StateError(f"page meta has no {error.args[0]!r}") from error
    if mode == "blind":
        return key + BLIND_SUFFIX
    if mode != "main":
        raise ValueError(f"unknown mode {mode!r}")
    return key


def meta_matches(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two metas describe the same page when session, hour and seed agree."""
    return all(str(a.get(field)) == str(b.get(field)) and field in a and field in b for field in ("session", "hour", "seed"))


def page_meta(page_dir: Path) -> dict[str, Any]:
    """The `meta` of a page directory's data.js."""
    data = read_js(Path(page_dir) / "data.js")
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise StateError(f"{Path(page_dir) / 'data.js'} has no meta")
    return data["meta"]


def page_question_ids(page_dir: Path) -> list[str]:
    return [q["id"] for q in read_js(Path(page_dir) / "data.js").get("questions", [])]


# ---------------------------------------------------------------- formats

RFID = "rfid"          # verdict of an answer taken from RFID because a person cannot judge it (docs/0003)
NOTE_MAX = 300


def _is_kept(record: Any) -> bool:
    """A record that says something: confirmed, marked wrong, or answered from RFID."""
    return isinstance(record, dict) and (record.get("confirmed") is True or record.get("verdict") in ("wrong", RFID))


def is_rfid(record: Any) -> bool:
    return isinstance(record, dict) and record.get("confirmed") is not True and record.get("verdict") == RFID


def _empty_state() -> dict[str, Any]:
    return {"index": 0, "filter": "all", "answers": {}}


def from_export(export: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """Convert the page's "导出结果" file into a snapshot. `verdict == "right"` means confirmed."""
    if mode is None:
        mode = "blind" if export.get("mode") == "blind" else "main"
    answers: dict[str, Any] = {}
    for qid, record in (export.get("answers") or {}).items():
        if not isinstance(record, dict):
            continue
        answers[qid] = {
            "map": dict(record.get("map") or {}),
            "ms": record.get("ms") or 0,
            "confirmed": record.get("verdict") == "right",
            "changed": bool(record.get("changed")),
            "verdict": record.get("verdict"),
        }
    return {
        "key": key_for(export["meta"], mode),
        "savedAt": export.get("exportedAt") or now_iso(),
        "state": {"index": 0, "filter": "all", "answers": answers},
    }


def parse_any(value: Any) -> dict[str, Any]:
    """A snapshot (browser snapshot or server file) or an export, as a snapshot. Not normalised."""
    if not isinstance(value, dict):
        raise StateError("not a JSON object")
    if isinstance(value.get("state"), dict) and "key" in value:
        state = value["state"]
        out = {
            "key": value["key"],
            "savedAt": value.get("savedAt"),
            "state": {
                "index": state.get("index", 0) if isinstance(state.get("index", 0), int) else 0,
                "filter": state.get("filter") if isinstance(state.get("filter"), str) else "all",
                "answers": state["answers"] if isinstance(state.get("answers"), dict) else {},
            },
        }
        if isinstance(value.get("rev"), int):
            out["rev"] = value["rev"]
        if isinstance(value.get("namedSince"), str):
            out["namedSince"] = value["namedSince"]
        return out
    if isinstance(value.get("meta"), dict) and isinstance(value.get("answers"), dict):
        return from_export(value)
    raise StateError("unknown format: neither a progress snapshot (key + state) nor an export (meta + answers)")


def load_any(path: Path) -> dict[str, Any]:
    """Read a progress snapshot or an export file and return it as a snapshot."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise StateError(f"{path} is not valid JSON: {error}") from error
    try:
        return parse_any(value)
    except StateError as error:
        raise StateError(f"{path}: {error}") from error


def check_key(snapshot: dict[str, Any], meta: dict[str, Any], mode: str = "main") -> None:
    """Refuse a snapshot that belongs to another page (session, hour, seed) or mode."""
    expected = key_for(meta, mode)
    if snapshot.get("key") != expected:
        raise StateError(f"progress key {snapshot.get('key')!r} does not match the page (expected {expected!r})")


# ---------------------------------------------------------------- pure operations

def normalize(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Copy of the snapshot without records that are neither confirmed nor marked wrong (the old page drops them on load)."""
    out = copy.deepcopy(snapshot)
    state = out.setdefault("state", _empty_state())
    state["answers"] = {qid: rec for qid, rec in (state.get("answers") or {}).items() if _is_kept(rec)}
    return out


def import_into(current: dict[str, Any] | None, incoming: dict[str, Any], now: str | None = None) -> dict[str, Any]:
    """Merge `incoming` into `current`: incoming records replace records of the same question ids, the others stay.

    Records neither confirmed nor wrong are dropped from `incoming`. index and filter stay as they are in `current`
    (taken from `incoming` when there is no `current`). The result keeps `current`'s key and rev. When there is a
    `current`, a question whose answer the import changes gets the next version, `via: "import"` and `at`, so pages
    that have it open see the change (docs/0002-multi-annotator.md); records of `current` that are neither confirmed
    nor wrong stay, they hold the version of their question.
    """
    incoming = normalize(incoming)
    if current is None:
        return incoming
    if current.get("key") != incoming.get("key"):
        raise StateError(f"cannot merge progress of {incoming.get('key')!r} into {current.get('key')!r}")
    merged = copy.deepcopy(current)
    answers = merged.setdefault("state", _empty_state()).setdefault("answers", {})
    stamp = now or now_iso()
    for qid, record in incoming["state"]["answers"].items():
        old = answers.get(qid)
        if content_of(old) == content_of(record):
            continue
        new = {k: v for k, v in copy.deepcopy(record).items() if k not in ("v", "by", "at", "via")}
        new.update({"v": version_of(old) + 1, "via": "import", "at": stamp})
        answers[qid] = new
    return merged


def summary(snapshot: dict[str, Any]) -> dict[str, int]:
    """Counts like the page header: confirmed, wrong (marked, not confirmed), changed (among confirmed), ms_total (time on counted records).

    Answers from RFID (docs/0003) add an "rfid" count, only when there are any (files without them print as before).
    """
    confirmed = wrong = changed = ms_total = rfid = 0
    for record in ((snapshot.get("state") or {}).get("answers") or {}).values():
        if not _is_kept(record):
            continue
        ms_total += int(record.get("ms") or 0)
        if record.get("confirmed") is True:
            confirmed += 1
            if record.get("changed"):
                changed += 1
        elif is_rfid(record):
            rfid += 1
        else:
            wrong += 1
    out = {"confirmed": confirmed, "wrong": wrong, "changed": changed, "ms_total": ms_total}
    if rfid:
        out["rfid"] = rfid
    return out


# ---------------------------------------------------------------- several people at once (docs/0002-multi-annotator.md)

NAME_MAX = 40
MS_ADD_MAX = 24 * 3600 * 1000


def content_of(record: Any) -> dict[str, Any] | None:
    """What a record says, for comparing two versions: None unless it is confirmed or marked wrong.

    Only the state (confirmed / wrong) and the map count; time, `changed`, `v`, `by`, `at` do not.
    """
    if not _is_kept(record):
        return None
    mapping = record.get("map") if isinstance(record.get("map"), dict) else {}
    kind = "confirmed" if record.get("confirmed") is True else (RFID if is_rfid(record) else "wrong")
    return {"state": kind, "map": {str(k): str(v) for k, v in sorted(mapping.items())}}


def version_of(record: Any) -> int:
    """The question's version: `v` of its record, 0 for an old record without one and for a question without a record."""
    value = record.get("v") if isinstance(record, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _ms(record: Any) -> int:
    value = record.get("ms") if isinstance(record, dict) else None
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0


def _stored(incoming: dict[str, Any] | None, previous: Any, ms_add: int, by: str, at: str) -> dict[str, Any]:
    """The record written for a new version of a question."""
    mapping = dict((incoming or {}).get("map") or {})
    content = content_of(incoming)
    if content is None:  # confirmed earlier, then edited without confirming again: keep the version, no answer
        out: dict[str, Any] = {"map": mapping, "confirmed": False}
    else:
        confirmed = content["state"] == "confirmed"
        out = {"map": mapping, "confirmed": confirmed, "verdict": {"confirmed": "right", "wrong": "wrong", RFID: RFID}[content["state"]]}
        if isinstance((incoming or {}).get("changed"), bool):
            out["changed"] = incoming["changed"]  # type: ignore[index]
        if isinstance((incoming or {}).get("note"), str) and incoming["note"].strip():  # type: ignore[index]
            out["note"] = incoming["note"].strip()[:NOTE_MAX]  # type: ignore[index]
    out["ms"] = _ms(previous) + ms_add
    out.update({"v": version_of(previous) + 1, "by": by, "at": at})
    return out


def check_changes(changes: Any, ids: set[str] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Validate the `changes` of a per-question save. Returns (valid items with defaults filled in, {qid: error}).

    Each item: {"base": int >= 0, "record": {map, confirmed, verdict, changed} | null, "msAdd": int >= 0}; an item
    without "record" only adds time. A bad item is refused on its own, so one question cannot block the others;
    time above MS_ADD_MAX is cut to it. Question ids must be in `ids` when given. Raises StateError only when
    `changes` itself is not a non-empty object.
    """
    if not isinstance(changes, dict) or not changes:
        raise StateError("changes must be a non-empty object {question id: change}")
    valid: dict[str, dict[str, Any]] = {}
    invalid: dict[str, str] = {}
    for qid, change in changes.items():
        try:
            valid[qid] = _check_change(qid, change, ids)
        except StateError as error:
            invalid[qid] = str(error)
    return valid, invalid


def _check_change(qid: str, change: Any, ids: set[str] | None) -> dict[str, Any]:
    if ids is not None and qid not in ids:
        raise StateError(f"unknown question {qid!r}")
    if not isinstance(change, dict):
        raise StateError(f"{qid}: a change must be an object")
    ms_add = change.get("msAdd", 0)
    if isinstance(ms_add, bool) or not isinstance(ms_add, (int, float)) or not math.isfinite(ms_add) or ms_add < 0:
        raise StateError(f"{qid}: msAdd must be a non-negative number")
    item: dict[str, Any] = {"msAdd": min(int(ms_add), MS_ADD_MAX)}
    if "record" in change:
        base = change.get("base")
        if isinstance(base, bool) or not isinstance(base, int) or base < 0:
            raise StateError(f"{qid}: base must be a non-negative integer")
        record = change["record"]
        if record is not None:
            if not isinstance(record, dict) or not isinstance(record.get("map", {}), dict):
                raise StateError(f"{qid}: record must be an object with a map")
            if not all(isinstance(k, str) and isinstance(v, str) and len(k) <= 8 and len(v) <= 16 for k, v in record.get("map", {}).items()):
                raise StateError(f"{qid}: map must be {{letter: answer}} strings")
            for field, kind in (("confirmed", bool), ("changed", bool), ("verdict", str), ("note", str)):
                if field in record and record[field] is not None and not isinstance(record[field], kind):
                    raise StateError(f"{qid}: {field} has the wrong type")
            if isinstance(record.get("note"), str) and len(record["note"]) > NOTE_MAX:
                raise StateError(f"{qid}: note is longer than {NOTE_MAX} characters")
        item.update({"base": base, "record": record})
    return item


def check_name(name: Any) -> str:
    """The annotator's name as stored: trimmed, 1-40 characters."""
    if not isinstance(name, str) or not name.strip():
        raise StateError("a name is required (by)")
    name = " ".join(name.split())
    if len(name) > NAME_MAX:
        raise StateError(f"the name is longer than {NAME_MAX} characters")
    return name


def apply_changes(snapshot: dict[str, Any], changes: dict[str, dict[str, Any]], *, by: str, at: str, client: str = "") -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]], bool]:
    """Merge one save of one page into a snapshot, question by question (docs/0002-multi-annotator.md section 6).

    For each question, with `cur` the record in the snapshot and `cv` its version:
      * the new answer says the same as `cur` (both confirmed / both wrong with the same map, or both without an
        answer): "same", no new version; the time is added;
      * `base == cv`, or `cur` has no answer (nobody's confirmed or wrong answer can be lost): "saved", version cv + 1,
        stamped with `by` and `at`, time added;
      * otherwise (someone else changed it since the page saw it, and it has an answer that differs): "conflict",
        nothing changes for this question, not even the time.
    An item without "record" only adds time to an existing record ("same"). `changes` must be the valid items of
    `check_changes`.
    Returns (new snapshot, {qid: {"status", "record"}}, log entries, whether anything changed). Pure: the input is
    not modified.
    """
    out = copy.deepcopy(snapshot)
    answers = out.setdefault("state", _empty_state()).setdefault("answers", {})
    results: dict[str, dict[str, Any]] = {}
    log: list[dict[str, Any]] = []
    changed = False
    for qid, change in changes.items():
        cur = answers.get(qid)
        cur = cur if isinstance(cur, dict) else None
        ms_add = change.get("msAdd", 0)
        if "record" not in change:  # time only
            if cur is not None and ms_add:
                cur["ms"] = _ms(cur) + ms_add
                changed = True
            results[qid] = {"status": "same", "record": copy.deepcopy(cur)}
            continue
        incoming, base, cv = change["record"], change["base"], version_of(cur)
        new_content, cur_content = content_of(incoming), content_of(cur)
        if new_content == cur_content:
            if cur is not None and ms_add:
                cur["ms"] = _ms(cur) + ms_add
                changed = True
            results[qid] = {"status": "same", "record": copy.deepcopy(cur)}
            log.append({"q": qid, "result": "same", "by": by, "client": client, "base": base, "current": cv})
        elif base == cv or cur_content is None:
            stored = _stored(incoming, cur, ms_add, by, at)
            answers[qid] = stored
            changed = True
            results[qid] = {"status": "saved", "record": copy.deepcopy(stored)}
            log.append({"q": qid, "result": "saved", "by": by, "client": client, "base": base, "from": cv, "to": stored["v"], "old": cur_content, "new": new_content})
        else:
            results[qid] = {"status": "conflict", "record": copy.deepcopy(cur)}
            log.append({"q": qid, "result": "conflict", "by": by, "client": client, "base": base, "current": cv,
                        "mine": new_content, "theirs": cur_content, "theirs_by": cur.get("by") if cur else None, "theirs_at": cur.get("at") if cur else None})
    return out, results, log, changed


def legacy_diff(current: dict[str, Any] | None, incoming: dict[str, Any], base: dict[str, Any] | None) -> tuple[bool, dict[str, dict[str, Any]]]:
    """An old page's whole-snapshot PUT, compared with the file: (says the same as the file?, its own changes).

    "The same" compares only the answers (confirmed / wrong and map) of every question, not index, filter or time.
    Its own changes are the questions where the snapshot differs from `base` (the file at the page's baseRev), each
    with base / mine / file contents; without `base` every difference from the file is listed.
    """
    def contents(snap: dict[str, Any] | None) -> dict[str, Any]:
        records = ((snap or {}).get("state") or {}).get("answers") or {}
        return {qid: content_of(r) for qid, r in records.items() if content_of(r) is not None}

    mine, file_now = contents(incoming), contents(current)
    if mine == file_now:
        return True, {}
    reference = contents(base) if base is not None else file_now
    own = {}
    for qid in sorted(set(mine) | set(reference)):
        if mine.get(qid) != reference.get(qid):
            own[qid] = {"base": reference.get(qid), "mine": mine.get(qid), "file": file_now.get(qid)}
    return False, own


# ---------------------------------------------------------------- overview (same rules as the check page's overview)

STATUSES = ("same", "changed", "unclear", "wrong", "rfid", "todo")   # "rfid" is listed in outputs only when there are such answers
# The page's flag table (BADGES in idgold/web/index.html): flag -> (label, counts as important)
FLAGS = {
    "no_model": ("模型没有答案", True), "unclear": ("模型有看不清的", True), "low": ("模型把握低", True),
    "medium": ("模型把握中等", False), "high": ("模型把握高", False), "tracker": ("和跟踪结果不同", True),
    "verify_wrong": ("复核：有问题", True), "verify_unclear": ("复核：看不清", True), "verify_ok": ("复核：通过", False),
    "no_verify": ("没有复核结果", True), "food": ("吃饭区", True), "still_unsure": ("两轮后仍拿不准", True),
}
MODEL_FLAGS = ("no_model", "unclear", "low", "medium", "high", "tracker")
REVIEW_FLAGS = ("verify_wrong", "verify_unclear", "verify_ok", "no_verify", "still_unsure")
CATEGORY_ORDER = ("high", "medium", "low", "unclear", "no_model", "tracker", "food", "verify_wrong", "verify_unclear", "verify_ok", "no_verify", "still_unsure")


def status_of(record: Any) -> str:
    """same / changed / unclear (confirmed with an "unclear" letter) / wrong (marked, not confirmed) / rfid / todo."""
    if isinstance(record, dict) and record.get("confirmed") is True:
        if "unclear" in (record.get("map") or {}).values():
            return "unclear"
        return "changed" if record.get("changed") else "same"
    if isinstance(record, dict) and record.get("verdict") == "wrong":
        return "wrong"
    if is_rfid(record):
        return RFID
    return "todo"


def overview(snapshot: dict[str, Any] | None, questions: list[dict[str, Any]], blind_ids: list[str] | None = None) -> dict[str, Any]:
    """Per-question status, counts, and per-category counts, as the check page's overview shows them.

    `questions` are the page's (data.js) questions. With `blind_ids` the questions are those of blind mode (page order),
    without flags, so there are no categories. Positions are 1-based, in page order (blind: blind-page order).
    """
    blind = blind_ids is not None
    if blind:
        wanted = set(blind_ids)
        questions = [q for q in questions if q["id"] in wanted]
    answers = ((snapshot or {}).get("state") or {}).get("answers") or {}
    has_model = not blind and any("model" in q for q in questions)
    has_review = not blind and any("verify" in q for q in questions)

    def visible(q: dict[str, Any]) -> list[str]:
        if blind:
            return []
        return [f for f in q.get("flags") or [] if f in FLAGS and (has_model if f in MODEL_FLAGS else has_review if f in REVIEW_FLAGS else True)]

    statuses = [status_of(answers.get(q["id"])) for q in questions]
    flags = [visible(q) for q in questions]
    important = [any(FLAGS[f][1] for f in fl) for fl in flags]
    kinds = tuple(st for st in STATUSES if st != RFID or RFID in statuses)   # "rfid" only shows up where there are such answers

    def count(selected: list[int]) -> dict[str, int]:
        out = dict.fromkeys(kinds, 0)
        for i in selected:
            out[statuses[i]] += 1
        return out

    every = list(range(len(questions)))
    categories = []
    if any(important):
        categories.append(("important", "重点段", [i for i in every if important[i]]))
        categories.append(("other", "其他段（不是重点段）", [i for i in every if not important[i]]))
    for flag in CATEGORY_ORDER:
        members = [i for i in every if flag in flags[i]]
        if members:
            categories.append((flag, FLAGS[flag][0], members))
    counts = count(every)
    return {
        "mode": "blind" if blind else "main",
        "total": len(questions),
        "confirmed": counts["same"] + counts["changed"] + counts["unclear"],
        "counts": counts,
        "segments": {st: [i + 1 for i in every if statuses[i] == st] for st in kinds},
        "ids": {st: [questions[i]["id"] for i in every if statuses[i] == st] for st in kinds},
        "categories": [{"key": key, "label": label, "total": len(members), "confirmed": sum(statuses[i] in ("same", "changed", "unclear") for i in members), "counts": count(members)} for key, label, members in categories],
    }


def ranges(numbers: list[int]) -> str:
    """[1, 2, 3, 7, 9, 10] -> "1-3,7,9-10"."""
    parts: list[str] = []
    for n in sorted(numbers):
        if parts and n == int(parts[-1].split("-")[-1]) + 1:
            parts[-1] = parts[-1].split("-")[0] + "-" + str(n)
        else:
            parts.append(str(n))
    return ",".join(parts)


# ---------------------------------------------------------------- files

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def history_dir(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".history")


def read_snapshot(path: Path) -> dict[str, Any] | None:
    """The snapshot saved at `path` (rev 0 when it has none), or None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    snapshot = load_any(path)
    snapshot.setdefault("rev", 0)
    return snapshot


def _write_history(path: Path, text: str, rev: int | str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        write_atomic(history_dir(path) / f"{stamp}-{rev}.json", text, overwrite=False)
    except FileExistsError:
        pass  # same second and same revision: identical save


def _write_snapshot(path: Path, snapshot: dict[str, Any], existing: dict[str, Any] | None, saved_at: str | None = None) -> dict[str, Any]:
    current_rev = existing["rev"] if existing else 0
    if existing is not None and current_rev == 0:
        _write_history(path, path.read_text(encoding="utf-8"), "legacy")
    elif existing is not None and _history_file(path, current_rev) is None:
        _write_history(path, path.read_text(encoding="utf-8"), current_rev)   # the version pages may compare with stays readable
    written = copy.deepcopy(snapshot)
    written["rev"] = current_rev + 1
    written["savedAt"] = saved_at or now_iso()
    text = json.dumps(written, ensure_ascii=False, separators=(",", ":"))
    write_atomic(path, text, overwrite=True)
    _write_history(path, text, written["rev"])
    return written


def save_snapshot(path: Path, snapshot: dict[str, Any], *, base_rev: int | None = None) -> dict[str, Any]:
    """Write `snapshot` to `path` atomically, with rev = (rev of the file) + 1 and a fresh savedAt.

    A copy goes to `<path>.history/<UTC timestamp>-<rev>.json`. With `base_rev` the save is refused (RevConflict)
    unless the file is at exactly that revision. A pre-existing file that was never saved by us (no rev, e.g. an old
    browser snapshot) is copied into the history first. Returns the snapshot as written. Callers that can race
    (the server) must hold a lock around the call.
    """
    path = Path(path)
    existing = read_snapshot(path)
    current_rev = existing["rev"] if existing else 0
    if base_rev is not None and base_rev != current_rev:
        raise RevConflict(current_rev, base_rev)
    return _write_snapshot(path, snapshot, existing)


def log_path(path: Path) -> Path:
    """The append-only log of per-question saves, conflicts and refused old-page saves: `<path>.log.jsonl`."""
    path = Path(path)
    return path.with_name(path.name + ".log.jsonl")


def append_log(path: Path, entries: list[dict[str, Any]]) -> None:
    """Append entries (one JSON object per line) to the log of the progress file `path`. A failure is reported on
    stderr and does not undo the save it describes (the history folder has every version anyway)."""
    if not entries:
        return
    target = log_path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        print(f"warning: could not append to {target}: {error}", file=sys.stderr, flush=True)


def _history_file(path: Path, rev: int) -> Path | None:
    folder = history_dir(path)
    if not folder.is_dir():
        return None
    suffix = f"-{rev}.json" if rev > 0 else "-legacy.json"
    matches = sorted(p for p in folder.iterdir() if p.name.endswith(suffix))
    return matches[-1] if matches else None


def history_snapshot(path: Path, rev: int) -> dict[str, Any] | None:
    """The version `rev` of a progress file from its history folder (rev 0: the copy of a file not written by us)."""
    found = _history_file(path, rev)
    if found is None:
        return None
    try:
        return load_any(found)
    except StateError:
        return None


def save_answers(path: Path, key: str, changes: dict[str, dict[str, Any]], *, by: str, client: str = "", invalid: dict[str, str] | None = None) -> dict[str, Any]:
    """One per-question save of one page (POST /api/answers): merge with `apply_changes`, write once if anything changed.

    Returns {"rev", "savedAt", "results", "written"}; `invalid` items (from `check_changes`) come back as
    {"status": "invalid", "error"} and are logged. The first write also stamps `namedSince`. Every question's
    outcome goes to the log. Callers that can race (the server) must hold a lock around the call.
    """
    path = Path(path)
    existing = read_snapshot(path)
    if existing is not None and existing.get("key") != key:
        raise StateError(f"progress key {existing.get('key')!r} does not match {key!r}")
    at = now_iso()
    snapshot = existing if existing is not None else {"key": key, "state": _empty_state()}
    merged, results, log, changed = apply_changes(snapshot, changes, by=by, at=at, client=client) if changes else (snapshot, {}, [], False)
    if changed:
        merged.setdefault("namedSince", at)
        written = _write_snapshot(path, merged, existing, saved_at=at)
        rev, saved_at = written["rev"], written["savedAt"]
    else:
        rev, saved_at = (existing or {}).get("rev", 0), (existing or {}).get("savedAt")
    for qid, error in (invalid or {}).items():
        results[qid] = {"status": "invalid", "error": error}
        log.append({"q": qid, "result": "invalid", "by": by, "client": client, "error": error})
    append_log(path, [{"at": at, "rev": rev, **entry} for entry in log])
    return {"rev": rev, "savedAt": saved_at, "results": results, "written": changed}


def legacy_put(path: Path, incoming: dict[str, Any], base_rev: int) -> tuple[bool, dict[str, Any]]:
    """An old page's PUT of its whole snapshot: never written (docs/0002-multi-annotator.md section 5.4).

    Returns (True, {"rev", "savedAt"}) when the snapshot's answers say the same as the file (nothing to do), else
    (False, {"rev", "savedAt", "changes"}) after logging the page's own changes (against the history version at
    `base_rev` when it exists). Callers must hold the server lock.
    """
    path = Path(path)
    current = read_snapshot(path)
    rev = current["rev"] if current else 0
    saved_at = current.get("savedAt") if current else None
    same, _ = legacy_diff(current, incoming, None)
    if same:
        return True, {"rev": rev, "savedAt": saved_at}
    if current is not None and base_rev == rev:
        base = current
    elif base_rev > 0 or current is not None:
        base = history_snapshot(path, base_rev)
    else:
        base = {"state": _empty_state()}
    _, own = legacy_diff(current, incoming, base)
    append_log(path, [{"at": now_iso(), "rev": rev, "result": "old-page-refused", "baseRev": base_rev, "baseFound": base is not None, "changes": own}])
    return False, {"rev": rev, "savedAt": saved_at, "changes": len(own)}


# ---------------------------------------------------------------- command line

def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _import_command(args: argparse.Namespace) -> int:
    mode = "blind" if args.blind else "main"
    meta = page_meta(args.page)
    try:
        incoming = load_any(args.file)
        check_key(incoming, meta, mode)
    except StateError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    existing = read_snapshot(out)
    if existing is not None and not (args.into or args.force):
        print(f"refused: {out} already exists; use --into to merge the imported records into it or --force to replace it (the old file is kept in {history_dir(out)})", file=sys.stderr)
        return 2
    if args.into and args.force:
        print("refused: --into and --force exclude each other", file=sys.stderr)
        return 2
    if existing is not None and existing.get("key") != incoming["key"]:
        print(f"refused: {out} belongs to {existing.get('key')!r}, not to this page", file=sys.stderr)
        return 2

    ids = set(page_question_ids(args.page))
    read_records = len(incoming["state"]["answers"])
    kept = normalize(incoming)
    dropped_incomplete = read_records - len(kept["state"]["answers"])
    unknown = [qid for qid in kept["state"]["answers"] if qid not in ids]
    for qid in unknown:
        del kept["state"]["answers"][qid]

    if existing is not None and args.force:
        _write_history(out, out.read_text(encoding="utf-8"), f"{existing['rev']}-replaced")
        result = kept
        before = existing["state"]["answers"]
        stamp = now_iso()
        for qid, record in result["state"]["answers"].items():          # versions never go back: pages compare them
            for field in ("by", "v", "via", "at"):
                record.pop(field, None)
            record.update({"v": version_of(before.get(qid)) + 1, "via": "import", "at": stamp})
    else:
        result = import_into(existing, kept)
    if result["state"]["index"] >= len(ids):  # an old snapshot saved after the last question would open on the "done" screen
        result["state"]["index"] = 0
    saved = save_snapshot(out, result)
    report = {
        "out": str(out),
        "rev": saved["rev"],
        "records_in_file": read_records,
        "imported": summary(kept),
        "dropped_neither_confirmed_nor_wrong": dropped_incomplete,
        "ignored_unknown_question_ids": len(unknown),
        "state_now": summary(saved),
    }
    _print_json(report)
    return 0


def _summary_command(args: argparse.Namespace) -> int:
    try:
        snapshot = load_any(args.state)
    except StateError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    _print_json(summary(snapshot))
    return 0


def _overview_command(args: argparse.Namespace) -> int:
    mode = "blind" if args.blind else "main"
    page_data = read_js(Path(args.page) / "data.js")
    meta = page_data["meta"]
    blind_ids = None
    if args.blind:
        blind = read_js(Path(args.page) / "blind.js")
        blind_ids = list(blind.get("ids") or []) if isinstance(blind, dict) else []
    snapshot = None
    if Path(args.state).exists():
        try:
            snapshot = load_any(args.state)
            check_key(snapshot, meta, mode)
        except StateError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    result = overview(snapshot, page_data.get("questions") or [], blind_ids)
    result["state_file"] = {"path": str(args.state), "rev": (snapshot or {}).get("rev"), "savedAt": (snapshot or {}).get("savedAt")} if snapshot else {"path": str(args.state), "missing": True}
    result["segments"] = {st: ranges(numbers) for st, numbers in result["segments"].items()}
    if not args.ids:
        del result["ids"]
    _print_json(result)
    return 0


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("state", help="import / convert check progress files", description="Check progress files: import an old browser snapshot or export, print counts or the overview.")
    sub = parser.add_subparsers(dest="state_command", required=True, metavar="<subcommand>")

    imp = sub.add_parser("import", help="import a browser snapshot / export / progress file for a page", description="Import a progress file (old browser snapshot, old or new export, or a progress file) into a state file. The file must belong to the page (session, hour, seed).")
    imp.add_argument("file", type=Path, help="snapshot ({key, savedAt, state}) or export ({meta, exportedAt, answers}) file")
    imp.add_argument("--page", type=Path, required=True, help="page directory (its data.js meta must match)")
    imp.add_argument("--out", type=Path, required=True, help="state file to write (the file `idgold server --state` keeps)")
    imp.add_argument("--into", action="store_true", help="merge into the existing --out: records of the same question are replaced, the others stay")
    imp.add_argument("--force", action="store_true", help="replace an existing --out (the old file is kept in the history folder)")
    imp.add_argument("--blind", action="store_true", help="the file is blind-mode progress (key ends in _blind)")
    imp.set_defaults(func=_import_command)

    summ = sub.add_parser("summary", help="print confirmed / wrong / changed counts of a state file", description="Print the counts of a progress file as JSON.")
    summ.add_argument("state", type=Path)
    summ.set_defaults(func=_summary_command)

    over = sub.add_parser("overview", help="per-question status and per-flag progress, like the check page's overview", description="Print what the check page's overview shows for a progress file: counts per status, the question numbers of each status (as ranges, 1-based in page order) and progress per flag. Read only. A missing state file counts as no progress.")
    over.add_argument("state", type=Path, help="progress file (state.json or state.blind.json)")
    over.add_argument("--page", type=Path, required=True, help="page directory (data.js; blind.js with --blind)")
    over.add_argument("--blind", action="store_true", help="blind-mode progress: the questions of blind.js, no flags")
    over.add_argument("--ids", action="store_true", help="also list the question ids of each status")
    over.set_defaults(func=_overview_command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="idgold")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["state", *(sys.argv[1:] if argv is None else argv)])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
