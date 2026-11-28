"""Frame grids for the optional LLM first pass: `idgold sheets`.

Each question is a short clip (640 x 640, 30 fps, 12 frozen frames at the start and at the end). The
grid keeps only the real frames (the frozen ones are dropped), picks 16 evenly spaced frames (32 when
either side has three or more mice) and tiles 16 of them into one 4 x 4 JPEG (tiles of 384 px by default).

The input is a clip directory: `data.js` (`window.GOLD`, no track ids) next to the clip files named in it
(`"clip": "clips/Q0001.mp4"`, relative to the directory; a directory whose `clips` is a symlink works).
The output directory holds `task.json` (written last, so a directory without it is unfinished) and the
JPEGs `Q0001_1.jpg`, `Q0001_2.jpg`, ... beside it. `--no-images` writes `task.json` only (the frames are
still counted with ffprobe, which decodes every clip).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from idgold.fileio import new_dir, read_js, write_json
from idgold.tools import ffmpeg_exe, ffprobe_exe

FREEZE_FRAMES = 12  # frozen frames at the start and at the end of every clip
GRID = 4  # 4 x 4 tiles per image
FPS = 30  # frame rate of the rendered clips (clip_seconds is computed from it)


def frame_count(path: Path, ffprobe: str | None = None) -> int:
    """Number of video frames in a clip (decodes it: ffprobe -count_frames)."""
    command = [ffprobe or ffprobe_exe(), "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {done.stderr.strip()[-300:]}")
    try:
        return int(done.stdout.strip().split(",")[0])
    except ValueError as error:
        raise RuntimeError(f"ffprobe gave no frame count for {path}: {done.stdout.strip()!r}") from error


def evenly(first: int, last: int, count: int) -> list[int]:
    if last <= first:
        return [first] * count
    return [round(first + (last - first) * i / (count - 1)) for i in range(count)]


def choose_frames(total: int, n_letters: int, n_numbers: int, *, small: int = 16, large: int = 32) -> list[int]:
    """Frame numbers shown for a clip of `total` frames: real frames only, `large` when either side has >= 3 mice."""
    first_real, last_real = FREEZE_FRAMES, total - FREEZE_FRAMES - 1
    count = large if max(n_letters, n_numbers) >= 3 else small
    return evenly(first_real, last_real, count)


def clip_seconds(total: int) -> float:
    return round((total - 2 * FREEZE_FRAMES) / FPS, 2)  # (last_real - first_real + 1) / FPS


def write_sheet(clip: Path, frames: list[int], tile: int, target: Path, ffmpeg: str | None = None) -> None:
    unique = sorted(set(frames))
    chooser = "+".join(f"eq(n\\,{n})" for n in unique)
    padded = f"select='{chooser}',scale={tile}:{tile},tile={GRID}x{GRID}"
    command = [ffmpeg or ffmpeg_exe(), "-v", "error", "-n", "-i", str(clip), "-vf", padded, "-frames:v", "1", "-q:v", "3", str(target)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or not target.exists():
        raise RuntimeError(f"ffmpeg failed on {clip}: {done.stderr.strip()[-300:]}")


def _resolve_clip(root: Path, relative: str) -> Path:
    for candidate in (root / relative, root / Path(relative).name):  # the second one: data.js sitting inside the clips folder
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"clip {relative!r} not found under {root}")


def read_ids(path: Path) -> list[str]:
    """Question ids from a text file (one per line, `#` comments allowed) or a JSON list."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return [str(item) for item in json.loads(text)]
    return [line.split("#")[0].strip() for line in text.splitlines() if line.split("#")[0].strip()]


def build_sheets(
    clips: Path,
    out: Path,
    *,
    images: bool = True,
    first: int | None = None,
    only: list[str] | None = None,
    workers: int = 4,
    tile: int = 384,
    small: int = 16,
    large: int = 32,
) -> dict[str, Any]:
    """Count frames, write the grid images (unless `images` is false) and `task.json`; return the task dict."""
    clips = Path(clips)
    data_file = clips / "data.js"
    if not data_file.is_file():
        raise FileNotFoundError(f"{data_file} not found: --clips must be the directory holding data.js and the clip files")
    questions = read_js(data_file)["questions"]
    if only is not None:
        known = {question["id"] for question in questions}
        unknown = [qid for qid in only if qid not in known]
        if unknown:
            raise ValueError(f"{len(unknown)} id(s) in --only are not in {data_file}: {', '.join(unknown[:5])}")
        wanted = set(only)
        questions = [question for question in questions if question["id"] in wanted]
    if first is not None:
        questions = questions[:first]
    if not questions:
        raise ValueError("no questions selected")
    paths = [_resolve_clip(clips, question["clip"]) for question in questions]
    ffprobe = ffprobe_exe()
    ffmpeg = ffmpeg_exe() if images else None
    out = new_dir(out)

    def one(index: int) -> dict[str, Any]:
        question, clip = questions[index], paths[index]
        total = frame_count(clip, ffprobe)
        if total <= 2 * FREEZE_FRAMES:
            raise ValueError(f"{clip} has {total} frames; a clip needs more than {2 * FREEZE_FRAMES} (the frozen frames at both ends)")
        chosen = choose_frames(total, len(question["in"]), len(question["out"]), small=small, large=large)
        names = []
        for page, start in enumerate(range(0, len(chosen), GRID * GRID), start=1):
            name = f"{question['id']}_{page}.jpg"
            if images:
                write_sheet(clip, chosen[start : start + GRID * GRID], tile, out / name, ffmpeg)
            names.append(name)
        return {
            "id": question["id"],
            "letters": [item["label"] for item in question["in"]],
            "numbers": [item["label"] for item in question["out"]],
            "frames_shown": len(set(chosen)),
            "clip_seconds": clip_seconds(total),
            "sheets": names,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        tasks = []
        for done, task in enumerate(pool.map(one, range(len(questions))), start=1):
            tasks.append(task)
            if done % 50 == 0:
                print(f"{done}/{len(questions)} questions", file=sys.stderr, flush=True)
    result = {"questions": tasks}
    write_json(out / "task.json", result, indent=1)
    return result


def run(args: argparse.Namespace) -> int:
    only = read_ids(args.only) if args.only else None
    try:
        result = build_sheets(args.clips, args.out, images=not args.no_images, first=args.first, only=only, workers=args.workers, tile=args.tile, small=args.small, large=args.large)
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(f"idgold sheets: {error}") from error
    total = sum(len(task["sheets"]) for task in result["questions"])
    note = "" if not args.no_images else " (--no-images: task.json only, no image files written)"
    print(f"questions={len(result['questions'])} sheets={total}{note}")
    return 0


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "sheets",
        help="frame grids (4x4 JPEG) for the optional LLM first pass",
        description="Turn the question clips into 4x4 frame grids and write task.json. The frozen frames at both ends are not shown.",
    )
    parser.add_argument("--clips", "--page", dest="clips", type=Path, required=True, help="directory holding data.js and the clip files it names (paths in data.js are relative to it)")
    parser.add_argument("--out", type=Path, required=True, help="new output directory: task.json and the JPEGs (must not exist)")
    parser.add_argument("--no-images", action="store_true", help="write task.json only (still counts the frames with ffprobe)")
    parser.add_argument("--first", type=int, default=None, help="use only the first N questions (after --only)")
    parser.add_argument("--only", type=Path, default=None, help="text file with the question ids to use (one per line) or a JSON list")
    parser.add_argument("--workers", type=int, default=4, help="parallel ffprobe / ffmpeg processes (default 4)")
    parser.add_argument("--tile", type=int, default=384, help="tile size in pixels (default 384)")
    parser.add_argument("--small", type=int, default=16, help="frames shown for a normal question (default 16)")
    parser.add_argument("--large", type=int, default=32, help="frames shown when either side has 3 or more mice (default 32)")
    parser.set_defaults(func=run)
    return parser
