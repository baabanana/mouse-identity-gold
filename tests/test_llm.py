"""`idgold llm`: requests, dry-run, parse-raw, submit and collect (with a fake client).

Nothing here touches the network or needs an API key, and nothing needs the `anthropic` package: the
client is replaced by a small fake object. One test checks the request keys against the SDK's own type
when the package happens to be installed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from idgold import llm

KEY = "test-" + "placeholder-not-a-real-key"  # not key-shaped, so the privacy check stays clean
SYSTEM_SHA256 = "dedbf9907de324529ce8042a21e7ec643c7079a160f7200cfc1b524634db7509"  # calibrated prompt text, pinned
STEPWISE_SHA256 = "cefd22c58597778acb410dd9aae409b3561aa4466ecb1d56f80c1fb5de162a69"


# ---------------------------------------------------------------------------------------------- helpers


def fake_jpeg(width: int, height: int, size: int, seed: int) -> bytes:
    """Not a viewable picture, but a valid JPEG header (SOI, JFIF, SOF0) followed by pseudo-random bytes."""
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    head = b"\xff\xd8" + app0 + sof
    body = hashlib.sha256(str(seed).encode()).digest() * (size // 32 + 1)
    return head + body[: size - len(head) - 2] + b"\xff\xd9"


TASKS = [
    {"id": "Q0001", "letters": ["A", "B"], "numbers": ["1", "2"], "frames_shown": 16, "clip_seconds": 1.17, "sheets": ["Q0001_1.jpg"]},
    {"id": "Q0002", "letters": ["A", "B", "C"], "numbers": ["1", "2"], "frames_shown": 32, "clip_seconds": 2.5, "sheets": ["Q0002_1.jpg", "Q0002_2.jpg"]},
    {"id": "Q0003", "letters": ["A", "B"], "numbers": ["1", "2", "3"], "frames_shown": 16, "clip_seconds": 3.0, "sheets": ["Q0003_1.jpg"]},
]


@pytest.fixture
def sheets_dir(tmp_path) -> Path:
    folder = tmp_path / "sheets"
    folder.mkdir()
    for number, task in enumerate(TASKS):
        for page, name in enumerate(task["sheets"]):
            (folder / name).write_bytes(fake_jpeg(1536, 1536, 1000 + 7 * number + page, seed=number * 10 + page))
    (folder / "task.json").write_text(json.dumps({"questions": TASKS}), encoding="utf-8")
    return folder


def parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    llm.add_parser(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(["llm", *argv])


def run(*argv: str) -> int:
    args = parse(*argv)
    return args.func(args)


def answer_text(letters: list[str], numbers: list[str], confidence: str = "high") -> str:
    items = [{"letter": letter, "answer": numbers[i] if i < len(numbers) else "gone"} for i, letter in enumerate(letters)]
    return json.dumps({"answers": items, "confidence": confidence, "note": "synthetic"})


# ------------------------------------------------------------------------------------- prompts, schema, validate


def test_prompts_and_defaults_are_the_calibrated_ones():
    assert hashlib.sha256(llm.SYSTEM.encode()).hexdigest() == SYSTEM_SHA256
    assert hashlib.sha256(llm.STEPWISE.encode()).hexdigest() == STEPWISE_SHA256
    assert llm.PROMPTS == {"plain": llm.SYSTEM, "stepwise": llm.SYSTEM + llm.STEPWISE}
    assert (llm.DEFAULT_MODEL, llm.DEFAULT_EFFORT, llm.DEFAULT_MAX_TOKENS) == ("claude-opus-5-5", "xhigh", 32000)
    assert llm.PRICES == {"claude-opus-5-5": (2.0, 10.0), "claude-sonnet-5-5": (1.0, 5.0)}
    assert llm.SCHEMA["required"] == ["answers", "confidence", "note"] and llm.SCHEMA["additionalProperties"] is False
    args = parse("dry-run", "--task", "t.json", "--out", "o.jsonl")
    assert (args.model, args.effort, args.variant, args.max_tokens) == ("claude-opus-5-5", "xhigh", "plain", 32000)


def test_validate():
    task = {"letters": ["A", "B"], "numbers": ["1", "2"]}

    def check(answers):
        return llm.validate(task, {"answers": [{"letter": letter, "answer": value} for letter, value in answers]})

    assert check([("A", "1"), ("B", "2")]) == []
    assert check([("B", "1"), ("A", "gone")]) == []
    assert check([("A", "gone"), ("B", "gone")]) == []  # gone and unclear may repeat
    assert check([("A", "unclear"), ("B", "unclear")]) == []
    assert "letters" in check([("A", "1")])[0]
    assert "letters" in check([("A", "1"), ("B", "2"), ("C", "gone")])[0]
    assert "letters" in check([("A", "1"), ("A", "2")])[0]
    assert "unknown answer" in check([("A", "1"), ("B", "7")])[0]
    assert "twice" in check([("A", "1"), ("B", "1")])[0]


# -------------------------------------------------------------------------------------------------- requests


def test_jpeg_size_and_sheet_info(tmp_path):
    data = fake_jpeg(1536, 1200, 500, seed=1)
    assert llm.jpeg_size(data) == (1536, 1200)
    assert llm.jpeg_size(b"not a jpeg") is None
    path = tmp_path / "a.jpg"
    path.write_bytes(data)
    info = llm.sheet_info(path)
    assert info == {"bytes": 500, "b64_chars": len(base64.b64encode(data)), "width": 1536, "height": 1200}
    path.write_bytes(b"garbage" * 10)
    assert (llm.sheet_info(path)["width"], llm.sheet_info(path)["height"]) == (1536, 1536)  # fallback: 4 x 4 tiles of 384


def test_build_request_shape(sheets_dir):
    task = TASKS[1]
    paths = [sheets_dir / name for name in task["sheets"]]
    request, size = llm.build_request(task, paths, llm.Settings())
    assert list(request) == ["custom_id", "params"] and request["custom_id"] == "Q0002"
    params = request["params"]
    assert params["model"] == "claude-opus-5-5" and params["max_tokens"] == 32000
    assert params["system"] == llm.SYSTEM
    assert params["output_config"] == {"effort": "xhigh", "format": {"type": "json_schema", "schema": llm.SCHEMA}}
    assert set(params) == {"model", "max_tokens", "system", "output_config", "messages"}  # no thinking, sampling or tool parameters
    (message,) = params["messages"]
    assert message["role"] == "user"
    *images, text = message["content"]
    assert len(images) == 2 and size == sum(len(i["source"]["data"]) for i in images)
    for image, path in zip(images, paths):
        assert image["type"] == "image" and image["source"]["type"] == "base64" and image["source"]["media_type"] == "image/jpeg"
        assert base64.b64decode(image["source"]["data"]) == path.read_bytes()
    assert text == {"type": "text", "text": "Start letters: A, B, C\nEnd numbers: 1, 2\nThe grid shows 32 evenly spaced frames from a 2.5 second clip."}
    json.dumps(request)  # serialisable as it stands


def test_build_request_options_and_redaction(sheets_dir):
    task = TASKS[0]
    paths = [sheets_dir / name for name in task["sheets"]]
    settings = llm.Settings(model="claude-sonnet-5-5", effort="high", variant="stepwise", max_tokens=1234)
    real, _ = llm.build_request(task, paths, settings)
    redacted, size = llm.build_request(task, paths, settings, redact=True)
    assert real["params"]["system"] == llm.SYSTEM + llm.STEPWISE
    assert real["params"]["output_config"]["effort"] == "high" and real["params"]["max_tokens"] == 1234
    digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    placeholder = redacted["params"]["messages"][0]["content"][0]["source"]["data"]
    assert digest in placeholder and str(paths[0].stat().st_size) in placeholder
    assert size == len(base64.b64encode(paths[0].read_bytes()))  # the size is still that of the real data
    real["params"]["messages"][0]["content"][0]["source"]["data"] = placeholder
    assert real == redacted  # nothing but the image data differs


def test_request_keys_are_known_to_the_sdk(sheets_dir):
    pytest.importorskip("anthropic")
    from typing import get_type_hints

    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

    request, _ = llm.build_request(TASKS[0], [sheets_dir / "Q0001_1.jpg"], llm.Settings())
    assert set(request["params"]) <= set(get_type_hints(MessageCreateParamsNonStreaming))


def test_plan_batches_respects_both_limits(monkeypatch):
    infos = {task["id"]: [{"b64_chars": 1000, "bytes": 750, "width": 1, "height": 1}] * len(task["sheets"]) for task in TASKS}
    assert [[t["id"] for t in group] for group in llm.plan_batches(TASKS, infos)] == [["Q0001", "Q0002", "Q0003"]]
    monkeypatch.setattr(llm, "BATCH_LIMIT_BYTES", 2500)
    assert [[t["id"] for t in group] for group in llm.plan_batches(TASKS, infos)] == [["Q0001"], ["Q0002"], ["Q0003"]]
    monkeypatch.setattr(llm, "BATCH_LIMIT_BYTES", 10**9)
    monkeypatch.setattr(llm, "BATCH_LIMIT_REQUESTS", 2)
    assert [[t["id"] for t in group] for group in llm.plan_batches(TASKS, infos)] == [["Q0001", "Q0002"], ["Q0003"]]
    assert llm.plan_batches([], {}) == []


def test_estimate(sheets_dir):
    paths = llm.locate_sheets(TASKS, sheets_dir)
    infos = {qid: [llm.sheet_info(p) for p in group] for qid, group in paths.items()}
    info = llm.estimate(TASKS, infos, llm.Settings())
    per_image = round(1536 * 1536 / 750)
    assert info["images"] == 4 and info["questions"] == 3 and info["batches"] == 1
    assert info["input_tokens_estimate"] > 4 * per_image
    assert info["input_cost_usd"] == round(info["input_tokens_estimate"] / 1e6 * 2.0, 2)
    assert info["output_cost_ceiling_usd"] == round(3 * 32000 / 1e6 * 10.0, 2) == 0.96
    assert "total_cost_assumed_usd" not in info
    typical = llm.estimate(TASKS, infos, llm.Settings(), assume_output_tokens=2000)
    low, mid, high = typical["total_cost_assumed_usd"].values()
    assert low < mid < high < typical["total_cost_ceiling_usd"]
    text = llm.format_estimate(typical)
    assert "output tokens" in text and "dominate" in text and "ceiling" in text and "2000" in text
    assert "--assume-output-tokens" in llm.format_estimate(info)


def test_missing_sheet_images_are_reported(sheets_dir):
    (sheets_dir / "Q0002_2.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="Q0002_2.jpg"):
        llm.locate_sheets(TASKS, sheets_dir)


# --------------------------------------------------------------------------------------------------- dry-run


def test_dry_run_writes_requests_without_image_data(sheets_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)  # no key needed
    had_sdk = "anthropic" in sys.modules
    out = tmp_path / "requests.jsonl"
    assert run("dry-run", "--task", str(sheets_dir / "task.json"), "--sheets", str(sheets_dir), "--out", str(out), "--assume-output-tokens", "2000") == 0
    assert ("anthropic" in sys.modules) == had_sdk  # not imported by a dry run
    printed = capsys.readouterr().out
    assert "ceiling" in printed and "dominate" in printed and "2000" in printed

    text = out.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]
    assert [line["custom_id"] for line in lines] == ["Q0001", "Q0002", "Q0003"]
    for name in ("Q0001_1.jpg", "Q0002_1.jpg", "Q0002_2.jpg", "Q0003_1.jpg"):
        raw = (sheets_dir / name).read_bytes()
        assert base64.b64encode(raw).decode() not in text and base64.b64encode(raw[:60]).decode() not in text
        assert hashlib.sha256(raw).hexdigest() in text
    # the same request that submit sends, apart from the image data
    for line, task in zip(lines, TASKS):
        real, _ = llm.build_request(task, [sheets_dir / name for name in task["sheets"]], llm.Settings())
        for item in real["params"]["messages"][0]["content"]:
            if item["type"] == "image":
                item["source"]["data"] = "<replaced>"
        for item in line["params"]["messages"][0]["content"]:
            if item["type"] == "image":
                assert item["source"]["data"].startswith("<omitted:")
                item["source"]["data"] = "<replaced>"
        assert line == real

    estimate = json.loads((tmp_path / "requests.estimate.json").read_text(encoding="utf-8"))
    assert estimate["questions"] == 3 and estimate["assumed_output_tokens_per_question"] == 2000
    assert estimate["model"] == "claude-opus-5-5" and estimate["effort"] == "xhigh"


def test_dry_run_refuses_to_overwrite_and_needs_the_images(sheets_dir, tmp_path):
    out = tmp_path / "requests.jsonl"
    out.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        run("dry-run", "--task", str(sheets_dir / "task.json"), "--out", str(out))
    assert out.read_text(encoding="utf-8") == "keep"
    (sheets_dir / "Q0001_1.jpg").unlink()
    with pytest.raises(SystemExit, match="Q0001_1.jpg"):
        run("dry-run", "--task", str(sheets_dir / "task.json"), "--out", str(tmp_path / "other.jsonl"))
    assert not (tmp_path / "other.jsonl").exists()


def test_importing_the_module_does_not_import_the_sdk():
    code = "import sys, idgold.llm; assert 'anthropic' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# -------------------------------------------------------------------------------------------------- parse-raw


def raw_lines() -> list[dict]:
    return [
        {"id": "Q0001", "type": "succeeded", "stop_reason": "end_turn", "text": answer_text(["A", "B"], ["2", "1"], "high"), "input_tokens": 4000, "output_tokens": 1500},
        {"id": "Q0002", "type": "succeeded", "stop_reason": "end_turn", "text": answer_text(["A", "B"], ["1", "2"]), "input_tokens": 7000, "output_tokens": 2000},  # wrong letters (C missing)
        {"id": "Q0003", "type": "succeeded", "stop_reason": "end_turn", "text": json.dumps({"answers": [{"letter": "A", "answer": "1"}, {"letter": "B", "answer": "1"}], "confidence": "low", "note": "x"}), "input_tokens": 4100, "output_tokens": 900},  # number twice
        {"id": "Q0004", "type": "succeeded", "stop_reason": "max_tokens", "text": "", "input_tokens": 3000, "output_tokens": 32000},
        {"id": "Q0005", "type": "errored"},
        {"id": "Q0006", "type": "succeeded", "stop_reason": "end_turn", "text": "not json at all", "input_tokens": 100, "output_tokens": 10},
        {"id": "Q0007", "type": "expired"},
    ]


EXTRA_TASKS = [
    {"id": f"Q000{n}", "letters": ["A", "B"], "numbers": ["1", "2"], "frames_shown": 16, "clip_seconds": 1.0, "sheets": [f"Q000{n}_1.jpg"]} for n in range(4, 9)
]  # Q0004 .. Q0008


def write_task(path: Path, tasks: list[dict]) -> Path:
    path.write_text(json.dumps({"questions": tasks}), encoding="utf-8")
    return path


def test_parse_raw_covers_every_outcome(tmp_path, capsys):
    task = write_task(tmp_path / "task.json", TASKS + EXTRA_TASKS)
    raw = tmp_path / "raw_results.jsonl"
    raw.write_text("".join(json.dumps(line) + "\n" for line in raw_lines()), encoding="utf-8")
    out = tmp_path / "parsed"
    assert run("parse-raw", "--task", str(task), "--raw", str(raw), "--model", "claude-opus-5-5", "--out", str(out)) == 0
    answers = json.loads((out / "model_answers.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert answers == {"answers": {"Q0001": {"A": "2", "B": "1"}}, "details": {"Q0001": {"confidence": "high", "note": "synthetic"}}}
    assert set(summary["failed"]) == {"Q0002", "Q0003", "Q0004", "Q0005", "Q0006", "Q0007"}
    assert "letters" in summary["failed"]["Q0002"]
    assert "number used twice" in summary["failed"]["Q0003"]
    assert summary["failed"]["Q0004"] == "stop_reason=max_tokens"
    assert summary["failed"]["Q0005"] == "errored" and summary["failed"]["Q0007"] == "expired"
    assert "not usable JSON" in summary["failed"]["Q0006"]
    assert summary["input_tokens"] == 4000 + 7000 + 4100 + 3000 + 100  # every succeeded request, failures included
    assert summary["output_tokens"] == 1500 + 2000 + 900 + 32000 + 10
    assert summary["estimated_usd"] == round(summary["input_tokens"] / 1e6 * 2.0 + summary["output_tokens"] / 1e6 * 10.0, 2)
    assert summary["model"] == "claude-opus-5-5" and summary["questions"] == 8 and summary["answered"] == 1
    assert summary["confidence"] == {"high": 1}
    assert summary["no_result"] == ["Q0008"]  # a question with no line at all is reported, not forgotten
    assert json.loads(capsys.readouterr().out) == summary


def test_parse_raw_prices_follow_the_model(tmp_path):
    task = write_task(tmp_path / "task.json", TASKS)
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps(raw_lines()[0]) + "\n", encoding="utf-8")
    run("parse-raw", "--task", str(task), "--raw", str(raw), "--model", "claude-sonnet-5-5", "--out", str(tmp_path / "s"))
    summary = json.loads((tmp_path / "s" / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "claude-sonnet-5-5" and summary["estimated_usd"] == round(4000 / 1e6 * 1.0 + 1500 / 1e6 * 5.0, 2)
    assert "no_result" in summary  # Q0002 and Q0003 have no line here


def test_parse_raw_refuses_overwrite_and_foreign_results(tmp_path):
    task = write_task(tmp_path / "task.json", TASKS)
    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"id": "Q9999", "type": "errored"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Q9999"):
        run("parse-raw", "--task", str(task), "--raw", str(raw), "--model", "claude-opus-5-5", "--out", str(tmp_path / "o1"))
    assert not (tmp_path / "o1").exists()
    raw.write_text(json.dumps(raw_lines()[0]) + "\n", encoding="utf-8")
    (tmp_path / "taken").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        run("parse-raw", "--task", str(task), "--raw", str(raw), "--model", "claude-opus-5-5", "--out", str(tmp_path / "taken"))
    raw.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="line 1"):
        run("parse-raw", "--task", str(task), "--raw", str(raw), "--model", "claude-opus-5-5", "--out", str(tmp_path / "o2"))


# ------------------------------------------------------------------------------------- submit and collect


class FakeBatches:
    def __init__(self, client: "FakeClient") -> None:
        self.client = client
        self.polls: dict[str, int] = {}

    def create(self, requests):
        if self.client.fail_at is not None and len(self.client.created) == self.client.fail_at:
            raise self.client.fail_with
        self.client.created.append(requests)
        return SimpleNamespace(id=f"batch_fake_{len(self.client.created)}")

    def retrieve(self, batch_id):
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        status = "ended" if self.polls[batch_id] > 1 else "in_progress"
        return SimpleNamespace(processing_status=status, request_counts=SimpleNamespace(processing=1))

    def results(self, batch_id):
        requests = self.client.created[int(batch_id.rsplit("_", 1)[1]) - 1]
        return [self.client.respond(request) for request in reversed(requests)]  # any order


class FakeClient:
    def __init__(self, fail_at=None, fail_with=None) -> None:
        self.created: list[list[dict]] = []
        self.fail_at, self.fail_with = fail_at, fail_with
        self.messages = SimpleNamespace(batches=FakeBatches(self))

    @staticmethod
    def respond(request):
        qid = request["custom_id"]
        task = next(t for t in TASKS if t["id"] == qid)
        if qid == "Q0003":
            error = SimpleNamespace(type="error", error=SimpleNamespace(type="invalid_request_error", message="bad request"))
            return SimpleNamespace(custom_id=qid, result=SimpleNamespace(type="errored", error=error))
        blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=answer_text(task["letters"], task["numbers"], "medium"))]
        stop = "max_tokens" if qid == "Q0002" else "end_turn"
        message = SimpleNamespace(stop_reason=stop, content=blocks, usage=SimpleNamespace(input_tokens=5000, output_tokens=2500))
        return SimpleNamespace(custom_id=qid, result=SimpleNamespace(type="succeeded", message=message))


def submit_args(sheets_dir: Path, run_dir: Path, *extra: str) -> list[str]:
    return ["submit", "--task", str(sheets_dir / "task.json"), "--sheets", str(sheets_dir), "--run", str(run_dir), *extra]


def forbid_client(monkeypatch):
    def refuse():
        raise AssertionError("the client must not be built")

    monkeypatch.setattr(llm, "make_client", refuse)


def test_submit_refuses_without_yes(sheets_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    forbid_client(monkeypatch)
    run_dir = tmp_path / "run"
    with pytest.raises(SystemExit, match="--yes"):
        run(*submit_args(sheets_dir, run_dir))
    out = capsys.readouterr().out
    assert "input tokens" in out and "ceiling" in out  # the estimate comes first
    assert KEY not in out
    assert not run_dir.exists()


def test_submit_refuses_without_the_key(sheets_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    forbid_client(monkeypatch)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run(*submit_args(sheets_dir, tmp_path / "run", "--yes"))
    assert not (tmp_path / "run").exists()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run(*submit_args(sheets_dir, tmp_path / "run", "--yes"))


def test_submit_refuses_a_second_time(sheets_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    forbid_client(monkeypatch)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "batches.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        run(*submit_args(sheets_dir, run_dir, "--yes"))
    (run_dir / "batches.json").unlink()
    (run_dir / "batches.partial.json").write_text('{"ids": ["x"]}', encoding="utf-8")
    with pytest.raises(SystemExit, match="paying twice|pay twice"):
        run(*submit_args(sheets_dir, run_dir, "--yes"))


def test_submit_and_collect_end_to_end(sheets_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(llm, "BATCH_LIMIT_BYTES", 4100)  # two batches: Q0001 + Q0002, then Q0003
    client = FakeClient()
    monkeypatch.setattr(llm, "make_client", lambda: client)
    run_dir = tmp_path / "run"

    assert run(*submit_args(sheets_dir, run_dir, "--yes")) == 0
    assert [[r["custom_id"] for r in batch] for batch in client.created] == [["Q0001", "Q0002"], ["Q0003"]]
    record = json.loads((run_dir / "batches.json").read_text(encoding="utf-8"))
    assert record == {"model": "claude-opus-5-5", "effort": "xhigh", "variant": "plain", "max_tokens": 32000, "ids": ["batch_fake_1", "batch_fake_2"], "questions": 3}
    assert json.loads((run_dir / "batches.partial.json").read_text(encoding="utf-8")) == {"ids": ["batch_fake_1", "batch_fake_2"]}
    # what was sent is what dry-run shows, with the image data in place
    sent = {r["custom_id"]: r for batch in client.created for r in batch}
    task = TASKS[1]
    expected, _ = llm.build_request(task, [sheets_dir / name for name in task["sheets"]], llm.Settings())
    assert sent["Q0002"] == expected

    answers_before = list(run_dir.iterdir())
    assert run("collect", "--task", str(sheets_dir / "task.json"), "--run", str(run_dir), "--poll-seconds", "0") == 0
    assert sorted(p.name for p in run_dir.iterdir()) == sorted([p.name for p in answers_before] + ["model_answers.json", "raw_results.jsonl", "summary.json"])
    raw = [json.loads(line) for line in (run_dir / "raw_results.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {line["id"]: line for line in raw}
    assert by_id["Q0001"]["stop_reason"] == "end_turn" and by_id["Q0001"]["input_tokens"] == 5000 and by_id["Q0001"]["output_tokens"] == 2500
    assert json.loads(by_id["Q0001"]["text"])["confidence"] == "medium"  # the text block was found behind the thinking block
    assert by_id["Q0002"]["stop_reason"] == "max_tokens"
    assert by_id["Q0003"] == {"id": "Q0003", "type": "errored", "error": {"type": "invalid_request_error", "message": "bad request"}}
    answers = json.loads((run_dir / "model_answers.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert answers["answers"] == {"Q0001": {"A": "1", "B": "2"}}
    assert summary["answered"] == 1 and summary["failed"] == {"Q0002": "stop_reason=max_tokens", "Q0003": "errored"}
    assert summary["input_tokens"] == 10000 and summary["output_tokens"] == 5000
    assert summary["estimated_usd"] == round(10000 / 1e6 * 2.0 + 5000 / 1e6 * 10.0, 2)

    # parse-raw on the saved raw file gives the same result as collect
    run("parse-raw", "--task", str(sheets_dir / "task.json"), "--raw", str(run_dir / "raw_results.jsonl"), "--model", "claude-opus-5-5", "--out", str(tmp_path / "again"))
    assert json.loads((tmp_path / "again" / "model_answers.json").read_text(encoding="utf-8")) == answers
    assert json.loads((tmp_path / "again" / "summary.json").read_text(encoding="utf-8")) == summary

    # collect never overwrites
    with pytest.raises(SystemExit, match="already exists"):
        run("collect", "--task", str(sheets_dir / "task.json"), "--run", str(run_dir), "--poll-seconds", "0")
    # the key is never printed or written
    assert KEY not in capsys.readouterr().out
    assert all(KEY not in path.read_text(encoding="utf-8") for path in run_dir.iterdir())


def test_collect_checks_before_it_waits(sheets_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    forbid_client(monkeypatch)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "batches.json").write_text(json.dumps({"model": "claude-opus-5-5", "ids": ["b"], "questions": 5}), encoding="utf-8")
    with pytest.raises(SystemExit, match="wrong --task"):
        run("collect", "--task", str(sheets_dir / "task.json"), "--run", str(run_dir))
    (run_dir / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        run("collect", "--task", str(sheets_dir / "task.json"), "--run", str(run_dir))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    (run_dir / "summary.json").unlink()
    (run_dir / "batches.json").write_text(json.dumps({"model": "claude-opus-5-5", "ids": ["b"], "questions": 3}), encoding="utf-8")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run("collect", "--task", str(sheets_dir / "task.json"), "--run", str(run_dir))


# ----------------------------------------------------------------------------------------- error messages


def fake_sdk(monkeypatch) -> SimpleNamespace:
    class APIStatusError(Exception):
        def __init__(self, message: str, status_code: int) -> None:
            super().__init__(message)
            self.message, self.status_code = message, status_code

    class AuthenticationError(APIStatusError):
        pass

    class RateLimitError(APIStatusError):
        pass

    class APIConnectionError(Exception):
        pass

    module = SimpleNamespace(APIStatusError=APIStatusError, AuthenticationError=AuthenticationError, RateLimitError=RateLimitError, APIConnectionError=APIConnectionError)
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return module


def test_api_errors_become_clean_messages(sheets_dir, tmp_path, monkeypatch):
    sdk = fake_sdk(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    cases = [
        (sdk.AuthenticationError("invalid x-api-key", 401), "authentication failed"),
        (sdk.RateLimitError("slow down", 429), "rate limited (HTTP 429)"),
        (sdk.APIStatusError("overloaded", 529), "API error 529: overloaded"),
        (sdk.APIConnectionError("boom"), "could not reach the API"),
    ]
    for number, (error, expected) in enumerate(cases):
        monkeypatch.setattr(llm, "make_client", lambda error=error: FakeClient(fail_at=0, fail_with=error))
        with pytest.raises(SystemExit, match=expected.replace("(", r"\(").replace(")", r"\)")) as caught:
            run(*submit_args(sheets_dir, tmp_path / f"run{number}", "--yes"))
        assert KEY not in str(caught.value)
        assert not (tmp_path / f"run{number}" / "batches.json").exists()
    with pytest.raises(RuntimeError, match="other"):  # anything that is not an SDK error passes through
        monkeypatch.setattr(llm, "make_client", lambda: FakeClient(fail_at=0, fail_with=RuntimeError("other")))
        run(*submit_args(sheets_dir, tmp_path / "run9", "--yes"))


def test_failure_after_the_first_batch_keeps_the_partial_record(sheets_dir, tmp_path, monkeypatch):
    sdk = fake_sdk(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(llm, "BATCH_LIMIT_BYTES", 4100)
    client = FakeClient(fail_at=1, fail_with=sdk.RateLimitError("slow down", 429))
    monkeypatch.setattr(llm, "make_client", lambda: client)
    run_dir = tmp_path / "run"
    with pytest.raises(SystemExit, match="batches.partial.json") as caught:
        run(*submit_args(sheets_dir, run_dir, "--yes"))
    assert "rate limited" in str(caught.value)
    assert json.loads((run_dir / "batches.partial.json").read_text(encoding="utf-8")) == {"ids": ["batch_fake_1"]}
    assert not (run_dir / "batches.json").exists()
    with pytest.raises(SystemExit, match="pay twice|paying twice"):  # a second submit would pay for the first batch again
        run(*submit_args(sheets_dir, run_dir, "--yes"))


def test_missing_sdk_and_client_construction(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` raise ImportError
    with pytest.raises(SystemExit, match=r"mouse-identity-gold\[llm\]"):
        llm.make_client()
    seen = {}

    class Anthropic:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Anthropic))
    assert isinstance(llm.make_client(), Anthropic)
    assert seen == {"api_key": KEY}
