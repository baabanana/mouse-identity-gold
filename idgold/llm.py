"""Optional first pass: ask a vision model which end number each start letter is (`idgold llm ...`).

The requests go through the Message Batches API (half price, results within 24 hours). The model sees the
4x4 frame grids made by `idgold sheets` and answers every start letter with an end number, `gone` or
`unclear`. Its answers only pre-fill the check page: a person checks every question afterwards.

Subcommands
-----------
    dry-run    build every request exactly as `submit` would, write them (images replaced by a size and
               sha256 placeholder) and print an estimate. No network, no API key.
    submit     send the requests as one or more batches. Needs ANTHROPIC_API_KEY in the environment and --yes.
    collect    wait for the batches, then write raw_results.jsonl, model_answers.json and summary.json.
    parse-raw  rebuild model_answers.json and summary.json from a saved raw_results.jsonl (offline).

The `anthropic` package is an optional dependency (`pip install "mouse-identity-gold[llm]"`), imported
only when a command really talks to the API. The API key is read from ANTHROPIC_API_KEY only and is never
printed or written anywhere.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from idgold.fileio import new_dir, read_json, write_atomic, write_json

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "xhigh"
DEFAULT_MAX_TOKENS = 32000
EFFORTS = ("low", "medium", "high", "xhigh", "max")
VARIANTS = ("plain", "stepwise")
# Batch prices, USD per million tokens (input, output): half of the standard rates.
PRICES = {"claude-opus-5-5": (2.0, 10.0), "claude-sonnet-5-5": (1.0, 5.0)}
# The API takes up to 100,000 requests or 256 MB per batch; stay well below both (base64 image bytes counted).
BATCH_LIMIT_BYTES = 180_000_000
BATCH_LIMIT_REQUESTS = 100_000
API_KEY_VARIABLE = "ANTHROPIC_API_KEY"

SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"letter": {"type": "string"}, "answer": {"type": "string"}},
                "required": ["letter", "answer"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "note": {"type": "string"},
    },
    "required": ["answers", "confidence", "note"],
    "additionalProperties": False,
}

SYSTEM = """You judge top-down video of identical-looking black mice, working only from the images.

Each image is a 4x4 grid of video frames from one clip, in time order, left to right then top to bottom. If there are two images, the second continues directly after the first. All tiles show the same fixed camera crop.

In the first few frames (black bar reading START) coloured boxes carry letters. In the last few frames (black bar reading END) coloured boxes carry numbers. In between, boxes are thin white with no labels: they come from an automatic tracker and may be wrong, so use them only as a hint about where a mouse is. Thin grey boxes are other mice outside this question. Letters, numbers and colours are random: a colour or label says nothing about which letter matches which number.

For every start letter, say which end number that same physical mouse is. The mice look identical, so follow each mouse's body position and motion through the frames.

Allowed answer for each letter:
- a number from the question's list of numbers (each number at most once within a question)
- "gone": that mouse has no matching numbered box at the end
- "unclear": you truly cannot tell. Prefer "unclear" over guessing, and do not assign a number you have no real basis for.

Answer every letter. Set confidence to high, medium or low for the question as a whole, and keep the note to one short sentence on how sure you are and why."""

STEPWISE = """

Before answering, work through the frames one at a time. For each mouse, follow its body from frame to frame and note roughly where it is in every frame. Note each moment when two mice touch, overlap or cross, and work out which body continues in which direction afterwards, using body shape, heading, and the direction of motion before and after. Decide who is who only after following every mouse across all frames."""
PROMPTS = {"plain": SYSTEM, "stepwise": SYSTEM + STEPWISE}

# Rough token model for the estimate (no network): image tokens ~ width * height / 750 up to the high-resolution
# cap, text (system prompt, schema, question text) ~ 3 characters per token. On the 729 questions of the first
# full run this gives an input total within about 1% of what the API billed; it is a guide, not a quote.
IMAGE_PIXELS_PER_TOKEN = 750
IMAGE_TOKEN_CAP = 4784
CHARS_PER_TOKEN = 3.0
FALLBACK_IMAGE_SIDE = 1536  # 4 x 4 tiles of 384 px, used when a JPEG header cannot be read


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    variant: str = "plain"
    max_tokens: int = DEFAULT_MAX_TOKENS

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Settings":
        return cls(model=args.model, effort=args.effort, variant=args.variant, max_tokens=args.max_tokens)


# --------------------------------------------------------------------------------------------- tasks and sheets


def load_tasks(path: Path) -> list[dict]:
    tasks = read_json(Path(path))["questions"]
    ids = [task["id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate question ids")
    return tasks


def sheet_path(sheets: Path, name: str) -> Path:
    """`sheets/name`, or `sheets/sheets/name` (the layout of the first runs)."""
    for candidate in (Path(sheets) / name, Path(sheets) / "sheets" / name):
        if candidate.is_file():
            return candidate
    return Path(sheets) / name


def locate_sheets(tasks: list[dict], sheets: Path) -> dict[str, list[Path]]:
    found, missing = {}, []
    for task in tasks:
        paths = [sheet_path(sheets, name) for name in task["sheets"]]
        missing += [str(path) for path in paths if not path.is_file()]
        found[task["id"]] = paths
    if missing:
        shown = ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else "")
        raise FileNotFoundError(f"{len(missing)} sheet image(s) not found (e.g. {shown}); run `idgold sheets` without --no-images first")
    return found


def jpeg_size(head: bytes) -> tuple[int, int] | None:
    """(width, height) from the start of a JPEG file, or None."""
    if head[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(head)
    while i + 4 <= n:
        if head[i] != 0xFF:
            i += 1
            continue
        marker = head[i + 1]
        if marker in (0x00, 0xFF):
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD9:  # markers without a length
            i += 2
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start of frame
            if i + 9 > n:
                return None
            return int.from_bytes(head[i + 7 : i + 9], "big"), int.from_bytes(head[i + 5 : i + 7], "big")
        i += 2 + int.from_bytes(head[i + 2 : i + 4], "big")
    return None


def sheet_info(path: Path) -> dict[str, int]:
    size = path.stat().st_size
    with open(path, "rb") as handle:
        dims = jpeg_size(handle.read(65536))
    width, height = dims or (FALLBACK_IMAGE_SIDE, FALLBACK_IMAGE_SIDE)
    return {"bytes": size, "b64_chars": 4 * ((size + 2) // 3), "width": width, "height": height}


# ---------------------------------------------------------------------------------------------------- requests


def user_text(task: dict) -> str:
    return f"Start letters: {', '.join(task['letters'])}\nEnd numbers: {', '.join(task['numbers'])}\nThe grid shows {task['frames_shown']} evenly spaced frames from a {task['clip_seconds']} second clip."


def build_request(task: dict, paths: list[Path], settings: Settings, *, redact: bool = False) -> tuple[dict, int]:
    """One batch request `{custom_id, params}` and the size of its base64 image data.

    With `redact`, every image's data is replaced by a placeholder with its size and sha256; nothing else
    differs from what is sent.
    """
    content, size = [], 0
    for path in paths:
        raw = Path(path).read_bytes()
        data = base64.standard_b64encode(raw).decode("ascii")
        size += len(data)
        if redact:
            data = f"<omitted: {len(raw)} bytes of image/jpeg, sha256 {hashlib.sha256(raw).hexdigest()}>"
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    content.append({"type": "text", "text": user_text(task)})
    params = {
        "model": settings.model,
        "max_tokens": settings.max_tokens,
        "system": PROMPTS[settings.variant],
        "output_config": {"effort": settings.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": content}],
    }
    return {"custom_id": task["id"], "params": params}, size


def plan_batches(tasks: list[dict], infos: dict[str, list[dict]]) -> list[list[dict]]:
    """Split the tasks (in order) into groups that stay under the batch size and request limits."""
    groups: list[list[dict]] = []
    current: list[dict] = []
    current_size = 0
    for task in tasks:
        size = sum(info["b64_chars"] for info in infos[task["id"]])
        if current and (current_size + size > BATCH_LIMIT_BYTES or len(current) >= BATCH_LIMIT_REQUESTS):
            groups.append(current)
            current, current_size = [], 0
        current.append(task)
        current_size += size
    if current:
        groups.append(current)
    return groups


# ------------------------------------------------------------------------------------------------- estimate


def estimate(tasks: list[dict], infos: dict[str, list[dict]], settings: Settings, assume_output_tokens: float | None = None) -> dict[str, Any]:
    """Rough input-token count and batch cost. Output tokens (thinking included) are not known in advance."""
    price_in, price_out = PRICES[settings.model]
    image_tokens = 0
    for task in tasks:
        for info in infos[task["id"]]:
            image_tokens += min(IMAGE_TOKEN_CAP, max(1, round(info["width"] * info["height"] / IMAGE_PIXELS_PER_TOKEN)))
    fixed_chars = len(PROMPTS[settings.variant]) + len(json.dumps(SCHEMA))
    text_tokens = round(sum(fixed_chars + len(user_text(task)) for task in tasks) / CHARS_PER_TOKEN)
    input_tokens = image_tokens + text_tokens
    questions = len(tasks)
    result: dict[str, Any] = {
        "model": settings.model,
        "effort": settings.effort,
        "variant": settings.variant,
        "max_tokens": settings.max_tokens,
        "questions": questions,
        "images": sum(len(infos[task["id"]]) for task in tasks),
        "image_bytes": sum(info["bytes"] for task in tasks for info in infos[task["id"]]),
        "batches": len(plan_batches(tasks, infos)),
        "batch_price_usd_per_mtok": {"input": price_in, "output": price_out},
        "input_tokens_estimate": input_tokens,
        "input_cost_usd": round(input_tokens / 1e6 * price_in, 2),
        "output_cost_ceiling_usd": round(questions * settings.max_tokens / 1e6 * price_out, 2),
    }
    result["total_cost_ceiling_usd"] = round(result["input_cost_usd"] + result["output_cost_ceiling_usd"], 2)
    if assume_output_tokens is not None:
        typical = questions * assume_output_tokens / 1e6 * price_out
        result["assumed_output_tokens_per_question"] = assume_output_tokens
        result["total_cost_assumed_usd"] = {
            "low (0.5x)": round(result["input_cost_usd"] + 0.5 * typical, 2),
            "assumed (1x)": round(result["input_cost_usd"] + typical, 2),
            "high (1.5x)": round(result["input_cost_usd"] + 1.5 * typical, 2),
        }
    return result


def format_estimate(info: dict[str, Any]) -> str:
    price = info["batch_price_usd_per_mtok"]
    lines = [
        f"model {info['model']}, effort {info['effort']}, variant {info['variant']}, max_tokens {info['max_tokens']}",
        f"{info['questions']} requests with {info['images']} images ({info['image_bytes'] / 1e6:.1f} MB) in {info['batches']} batch(es)",
        f"batch price: ${price['input']:g}/MTok input, ${price['output']:g}/MTok output",
        f"input tokens (rough estimate): {info['input_tokens_estimate']:,} -> about ${info['input_cost_usd']:.2f}",
        "output tokens are not known in advance and dominate the cost (thinking at this effort is billed as output):",
        f"  ceiling, every request using all {info['max_tokens']} output tokens: ${info['total_cost_ceiling_usd']:.2f} in total",
    ]
    if "total_cost_assumed_usd" in info:
        spread = ", ".join(f"{label} ${value:.2f}" for label, value in info["total_cost_assumed_usd"].items())
        lines.append(f"  assuming {info['assumed_output_tokens_per_question']:g} output tokens per question: {spread} in total")
    else:
        lines.append("  pass --assume-output-tokens N (average output tokens per question) for a typical figure")
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------- api access


def import_anthropic() -> Any:
    try:
        import anthropic
    except ImportError as error:
        raise SystemExit('the anthropic package is not installed: pip install "mouse-identity-gold[llm]" (or: uv sync --extra llm). `idgold llm dry-run` and `parse-raw` work without it.') from error
    return anthropic


def require_api_key() -> None:
    if not os.environ.get(API_KEY_VARIABLE):
        raise SystemExit(f"{API_KEY_VARIABLE} is not set: export it in this shell (it is the only place the key is read from) and run the command again")


def make_client() -> Any:
    """The Anthropic client. The key comes from the environment only and is passed straight to the SDK."""
    anthropic = import_anthropic()
    return anthropic.Anthropic(api_key=os.environ[API_KEY_VARIABLE])


def describe_api_error(error: BaseException) -> str | None:
    """A one-line message for an error raised by the anthropic SDK, or None for anything else."""
    anthropic = sys.modules.get("anthropic")
    if anthropic is None:
        return None

    def is_a(name: str) -> bool:
        cls = getattr(anthropic, name, None)
        return isinstance(cls, type) and isinstance(error, cls)

    status = getattr(error, "status_code", "?")
    if is_a("AuthenticationError"):
        return f"authentication failed: check the key in {API_KEY_VARIABLE}"
    if is_a("RateLimitError"):
        return f"rate limited (HTTP {status}): wait a while and run the command again"
    if is_a("APIStatusError"):
        return f"API error {status}: {getattr(error, 'message', error)}"
    if is_a("APIConnectionError"):
        return "could not reach the API (network error): check the connection and run the command again"
    return None


@contextlib.contextmanager
def clean_api_errors(after: str = "") -> Iterator[None]:
    try:
        yield
    except Exception as error:
        message = describe_api_error(error)
        if message is None:
            raise
        raise SystemExit(f"{message}{after}") from error


# ------------------------------------------------------------------------------------------------- validation


def validate(task: dict, parsed: dict) -> list[str]:
    problems = []
    given = [item["letter"] for item in parsed["answers"]]
    if sorted(given) != sorted(task["letters"]):
        problems.append(f"letters {given} != {task['letters']}")
    numbers = [item["answer"] for item in parsed["answers"] if item["answer"] not in ("unclear", "gone")]
    if any(n not in task["numbers"] for n in numbers):
        problems.append(f"unknown answer in {numbers}")
    if len(numbers) != len(set(numbers)):
        problems.append(f"number used twice in {numbers}")
    return problems


def analyse(tasks: dict[str, dict], records: list[dict], model: str) -> tuple[dict, dict]:
    """The raw result records -> (`model_answers.json` content, `summary.json` content).

    A request that did not succeed, did not stop with end_turn (for example max_tokens) or whose answer fails
    `validate` is a failure and has no answer. Usage is summed over every succeeded request, failures included.
    """
    unknown = sorted({record["id"] for record in records if record["id"] not in tasks})
    if unknown:
        raise ValueError(f"{len(unknown)} result(s) belong to questions that are not in the task file (e.g. {', '.join(unknown[:3])}): wrong --task?")
    answers, details, failures, usage = {}, {}, {}, Counter()
    for record in records:
        qid, kind = record["id"], record["type"]
        if kind != "succeeded":
            failures[qid] = kind
            continue
        usage["input"] += record["input_tokens"]
        usage["output"] += record["output_tokens"]
        if record["stop_reason"] != "end_turn":
            failures[qid] = f"stop_reason={record['stop_reason']}"
            continue
        try:
            parsed = json.loads(record["text"])
            problems = validate(tasks[qid], parsed)
        except (ValueError, KeyError, TypeError) as error:
            problems = [f"answer is not usable JSON ({type(error).__name__})"]
        if problems:
            failures[qid] = "; ".join(problems)
            continue
        answers[qid] = {item["letter"]: item["answer"] for item in parsed["answers"]}
        details[qid] = {"confidence": parsed["confidence"], "note": parsed["note"]}
    input_price, output_price = PRICES[model]
    cost = usage["input"] / 1e6 * input_price + usage["output"] / 1e6 * output_price
    summary = {
        "model": model,
        "questions": len(tasks),
        "answered": len(answers),
        "failed": failures,
        "input_tokens": usage["input"],
        "output_tokens": usage["output"],
        "estimated_usd": round(cost, 2),
        "confidence": dict(Counter(d["confidence"] for d in details.values())),
    }
    missing = sorted(set(tasks) - {record["id"] for record in records})
    if missing:  # only when the raw file does not cover every question (never the case for a complete run)
        summary["no_result"] = missing
    return {"answers": answers, "details": details}, summary


def read_raw(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except ValueError as error:
                    raise ValueError(f"{path} line {number} is not JSON") from error
    return records


def write_outputs(folder: Path, answers: dict, summary: dict) -> None:
    write_json(folder / "model_answers.json", answers, indent=1)
    write_json(folder / "summary.json", summary, indent=1)


# --------------------------------------------------------------------------------------------------- commands


def _settings_and_tasks(args: argparse.Namespace) -> tuple[Settings, list[dict], dict[str, list[Path]], dict[str, list[dict]]]:
    settings = Settings.from_args(args)
    tasks = load_tasks(args.task)
    sheets = args.sheets if args.sheets is not None else Path(args.task).parent
    paths = locate_sheets(tasks, sheets)
    infos = {qid: [sheet_info(path) for path in group] for qid, group in paths.items()}
    return settings, tasks, paths, infos


def dry_run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    side = out.with_name(out.stem + ".estimate.json")
    for target in (out, side):
        if target.exists():
            raise SystemExit(f"{target} already exists; results are never overwritten")
    settings, tasks, paths, infos = _settings_and_tasks(args)
    lines = []
    for task in tasks:
        request, _ = build_request(task, paths[task["id"]], settings, redact=True)
        lines.append(json.dumps(request))
    info = estimate(tasks, infos, settings, args.assume_output_tokens)
    write_atomic(out, "\n".join(lines) + "\n")
    write_json(side, info, indent=1)
    print(format_estimate(info))
    print(f"wrote {len(lines)} requests (image data replaced by size and sha256) to {out}; estimate in {side}")
    return 0


def submit(args: argparse.Namespace) -> int:
    run = Path(args.run)
    record, partial = run / "batches.json", run / "batches.partial.json"
    if record.exists():
        raise SystemExit(f"{record} already exists; not submitting twice")
    if partial.exists():
        raise SystemExit(f"{partial} exists: an earlier submit stopped halfway and those batches are already running (and billed). Collect or cancel them first; submitting again would pay twice")
    settings, tasks, paths, infos = _settings_and_tasks(args)
    print(format_estimate(estimate(tasks, infos, settings, args.assume_output_tokens)), flush=True)
    if not args.yes:
        raise SystemExit("not submitting: this spends money; look at the estimate above and run again with --yes")
    require_api_key()
    client = make_client()
    groups = plan_batches(tasks, infos)
    run.mkdir(parents=True, exist_ok=True)
    ids: list[str] = []
    note = f"\nbatches created before the failure are listed in {partial} (they keep running and are billed); do not submit again, collect them or cancel them in the console"
    for group in groups:
        requests = [build_request(task, paths[task["id"]], settings)[0] for task in group]
        with clean_api_errors(note if ids else ""):
            batch = client.messages.batches.create(requests=requests)
        ids.append(batch.id)
        print(f"submitted {batch.id} with {len(group)} requests", flush=True)
        write_json(partial, {"ids": ids}, overwrite=True)
    write_json(record, {"model": settings.model, "effort": settings.effort, "variant": settings.variant, "max_tokens": settings.max_tokens, "ids": ids, "questions": len(tasks)}, indent=1)
    return 0


def raw_record(result: Any) -> dict:
    """One line of raw_results.jsonl from a batch result object."""
    qid, kind = result.custom_id, result.result.type
    if kind != "succeeded":
        line = {"id": qid, "type": kind}
        error = getattr(result.result, "error", None)
        if error is not None:
            line["error"] = {"type": getattr(getattr(error, "error", error), "type", None), "message": getattr(getattr(error, "error", error), "message", None)}
        return line
    message = result.result.message
    text = next((block.text for block in message.content if block.type == "text"), "")
    return {"id": qid, "type": kind, "stop_reason": message.stop_reason, "text": text, "input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}


def collect(args: argparse.Namespace) -> int:
    run = Path(args.run)
    targets = [run / name for name in ("raw_results.jsonl", "model_answers.json", "summary.json")]
    for target in targets:
        if target.exists():
            raise SystemExit(f"{target} already exists; results are never overwritten")
    record = read_json(run / "batches.json")
    ids, model = record["ids"], record["model"]
    if model not in PRICES:
        raise SystemExit(f"{run / 'batches.json'} names model {model!r}, which has no price in this tool")
    tasks = {task["id"]: task for task in load_tasks(args.task)}
    if "questions" in record and record["questions"] != len(tasks):
        raise SystemExit(f"{args.task} has {len(tasks)} questions but the run was submitted with {record['questions']}: wrong --task?")
    require_api_key()
    client = make_client()
    records: list[dict] = []
    with clean_api_errors():
        for batch_id in ids:
            while True:
                batch = client.messages.batches.retrieve(batch_id)
                if batch.processing_status == "ended":
                    break
                print(f"{batch_id}: {batch.request_counts}", flush=True)
                time.sleep(args.poll_seconds)
        for batch_id in ids:
            records.extend(raw_record(result) for result in client.messages.batches.results(batch_id))
    write_atomic(targets[0], "".join(json.dumps(item) + "\n" for item in records))  # the raw answers are saved before anything can fail
    answers, summary = _analyse_or_exit(tasks, records, model)
    write_outputs(run, answers, summary)
    print(json.dumps(summary), flush=True)
    return 0


def _analyse_or_exit(tasks: dict[str, dict], records: list[dict], model: str) -> tuple[dict, dict]:
    try:
        return analyse(tasks, records, model)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def parse_raw(args: argparse.Namespace) -> int:
    tasks = {task["id"]: task for task in load_tasks(args.task)}
    try:
        records = read_raw(args.raw)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    answers, summary = _analyse_or_exit(tasks, records, args.model)
    out = new_dir(args.out)
    write_outputs(out, answers, summary)
    print(json.dumps(summary), flush=True)
    return 0


def _guard(function: Any) -> Any:
    """Turn the expected user errors of a subcommand into a clean exit message."""

    def wrapper(args: argparse.Namespace) -> int:
        try:
            return function(args)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise SystemExit(f"idgold llm {args.llm_command}: {error}") from error

    wrapper.__name__ = function.__name__
    return wrapper


# ------------------------------------------------------------------------------------------------- parser


def _add_request_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", type=Path, required=True, help="task.json from `idgold sheets`")
    parser.add_argument("--sheets", type=Path, default=None, help="directory with the grid JPEGs (default: the folder of --task)")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES), help=f"default {DEFAULT_MODEL}")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS, help=f"thinking effort (default {DEFAULT_EFFORT})")
    parser.add_argument("--variant", default="plain", choices=VARIANTS, help="prompt variant (default plain, the calibrated one)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"output token limit per request, thinking included (default {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--assume-output-tokens", type=float, default=None, metavar="N", help="average output tokens per question, only to print a typical cost next to the ceiling")


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "llm",
        help="optional LLM first pass through the Message Batches API",
        description="Pre-answer the questions with a vision model (a person still checks every one). Needs the optional `anthropic` package and ANTHROPIC_API_KEY for submit and collect only.",
    )
    sub = parser.add_subparsers(dest="llm_command", required=True, metavar="<step>")

    dry = sub.add_parser("dry-run", help="write the requests (images replaced by size/sha256) and estimate the cost; no network", description="Build every request exactly as `submit` would and write them without image data. No network and no API key.")
    _add_request_options(dry)
    dry.add_argument("--out", type=Path, required=True, help="requests.jsonl to write (must not exist); the estimate goes to <name>.estimate.json beside it")
    dry.set_defaults(func=_guard(dry_run))

    send = sub.add_parser("submit", help="send the batches (costs money; needs ANTHROPIC_API_KEY and --yes)", description="Send the requests as batches. Prints the estimate first. Refuses without --yes and if the run already has batches.json.")
    _add_request_options(send)
    send.add_argument("--run", type=Path, required=True, help="run directory for batches.json")
    send.add_argument("--yes", action="store_true", help="confirm that the estimated cost is accepted")
    send.set_defaults(func=_guard(submit))

    fetch = sub.add_parser("collect", help="wait for the batches and write the answers", description="Poll the batches until they end, then write raw_results.jsonl, model_answers.json and summary.json into the run directory.")
    fetch.add_argument("--task", type=Path, required=True, help="task.json used for the submit")
    fetch.add_argument("--run", type=Path, required=True, help="run directory holding batches.json")
    fetch.add_argument("--poll-seconds", type=float, default=60, help="seconds between status checks (default 60)")
    fetch.set_defaults(func=_guard(collect))

    parse = sub.add_parser("parse-raw", help="rebuild the answers from a saved raw_results.jsonl (offline)", description="Same logic as `collect`, from an existing raw_results.jsonl: no network, no key.")
    parse.add_argument("--task", type=Path, required=True, help="task.json the raw results belong to")
    parse.add_argument("--raw", type=Path, required=True, help="raw_results.jsonl")
    parse.add_argument("--model", required=True, choices=sorted(PRICES), help="model the run used (sets the prices)")
    parse.add_argument("--out", type=Path, required=True, help="new directory for model_answers.json and summary.json (must not exist)")
    parse.set_defaults(func=_guard(parse_raw))
    return parser
