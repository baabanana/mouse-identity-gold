"""`idgold sheets` on two tiny synthetic clips (ffmpeg lavfi; skipped when ffmpeg / ffprobe are missing).

In the clips frame `n` carries a bright vertical line in pixel column `n` of a 64 x 64 picture, so the
column of the line in a grid tile says which frame the tile shows.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from idgold import sheets
from idgold.fileio import write_js
from idgold.tools import ffmpeg_exe, ffprobe_exe

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

try:
    FFMPEG, FFPROBE = ffmpeg_exe(), ffprobe_exe()
except RuntimeError:
    pytest.skip("ffmpeg / ffprobe not installed", allow_module_level=True)

TOTAL = 64  # 12 frozen + 40 real + 12 frozen
SIDE = 64  # clip size = tile size, so a tile is the frame itself


def make_clip(path: Path, frames: int = TOTAL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    expression = r"geq=lum='if(eq(X\,N)\,255\,16)':cb=128:cr=128"
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s={SIDE}x{SIDE}:r=30", "-vf", f"format=yuv420p,{expression}", "-frames:v", str(frames), "-c:v", "mpeg4", "-q:v", "1", str(path)],
        check=True,
    )


def gold(questions: list[dict]) -> dict:
    return {"meta": {"session": "synthetic", "hour": "h", "f0": 0, "f1": 1, "seed": 1}, "questions": questions}


def question(qid: str, n_in: int, n_out: int) -> dict:
    return {
        "id": qid,
        "clip": f"clips/{qid}.mp4",
        "seconds": 2.13,
        "in": [{"label": chr(65 + i), "colour": "#ff0000"} for i in range(n_in)],
        "out": [{"label": str(i + 1), "colour": "#00ff00"} for i in range(n_out)],
    }


@pytest.fixture(scope="module")
def clip_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("clipdir")
    write_js(root / "data.js", "GOLD", gold([question("Q0001", 2, 2), question("Q0002", 3, 2)]))
    make_clip(root / "clips" / "Q0001.mp4")
    make_clip(root / "clips" / "Q0002.mp4")
    return root


def tile_frames(sheet: Path) -> list[int]:
    """Frame numbers shown by the tiles of one grid image (raster order), read from the bright column."""
    image = cv2.imread(str(sheet), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (4 * SIDE, 4 * SIDE)
    shown = []
    for row in range(4):
        for col in range(4):
            tile = image[row * SIDE : (row + 1) * SIDE, col * SIDE : (col + 1) * SIDE]
            shown.append(int(np.argmax(tile.mean(axis=0))))
    return shown


def test_choose_frames_rules():
    chosen = sheets.choose_frames(TOTAL, 2, 2)
    assert len(chosen) == 16 and chosen[0] == 12 and chosen[-1] == TOTAL - 13 == 51
    assert chosen == sorted(chosen) and len(set(chosen)) == 16
    assert chosen == [round(12 + (51 - 12) * i / 15) for i in range(16)]
    assert len(sheets.choose_frames(TOTAL, 3, 1)) == 32  # three mice at the start
    assert len(sheets.choose_frames(TOTAL, 1, 4)) == 32  # or at the end
    assert sheets.choose_frames(TOTAL, 2, 2, small=8) == sheets.evenly(12, 51, 8)
    assert sheets.clip_seconds(TOTAL) == round(40 / 30, 2) == 1.33
    assert sheets.evenly(5, 5, 4) == [5, 5, 5, 5]


def test_sheets_task_and_images(clip_dir, tmp_path):
    out = tmp_path / "sheets"
    task = sheets.build_sheets(clip_dir, out, tile=SIDE)
    on_disk = json.loads((out / "task.json").read_text(encoding="utf-8"))
    assert on_disk == task
    first, second = task["questions"]
    assert first == {"id": "Q0001", "letters": ["A", "B"], "numbers": ["1", "2"], "frames_shown": 16, "clip_seconds": 1.33, "sheets": ["Q0001_1.jpg"]}
    assert second == {"id": "Q0002", "letters": ["A", "B", "C"], "numbers": ["1", "2"], "frames_shown": 32, "clip_seconds": 1.33, "sheets": ["Q0002_1.jpg", "Q0002_2.jpg"]}
    assert sorted(path.name for path in out.glob("*.jpg")) == ["Q0001_1.jpg", "Q0002_1.jpg", "Q0002_2.jpg"]

    # the tiles show exactly the chosen real frames, in order; the frozen frames (0-11, 52-63) are never shown
    assert tile_frames(out / "Q0001_1.jpg") == sheets.choose_frames(TOTAL, 2, 2)
    wanted = sheets.choose_frames(TOTAL, 3, 2)
    assert tile_frames(out / "Q0002_1.jpg") == wanted[:16]
    assert tile_frames(out / "Q0002_2.jpg") == wanted[16:]
    assert min(wanted) == 12 and max(wanted) == 51


def test_no_images_writes_only_task_json(clip_dir, tmp_path):
    full = sheets.build_sheets(clip_dir, tmp_path / "a", tile=SIDE)
    bare = sheets.build_sheets(clip_dir, tmp_path / "b", images=False)
    assert bare == full
    assert sorted(path.name for path in (tmp_path / "b").iterdir()) == ["task.json"]
    assert json.loads((tmp_path / "b" / "task.json").read_text(encoding="utf-8")) == json.loads((tmp_path / "a" / "task.json").read_text(encoding="utf-8"))


def test_first_only_and_workers(clip_dir, tmp_path):
    assert [t["id"] for t in sheets.build_sheets(clip_dir, tmp_path / "f", images=False, first=1)["questions"]] == ["Q0001"]
    assert [t["id"] for t in sheets.build_sheets(clip_dir, tmp_path / "o", images=False, only=["Q0002"])["questions"]] == ["Q0002"]
    one = sheets.build_sheets(clip_dir, tmp_path / "w1", images=False, workers=1)
    many = sheets.build_sheets(clip_dir, tmp_path / "w3", images=False, workers=3)
    assert one == many
    with pytest.raises(ValueError, match="Q9999"):
        sheets.build_sheets(clip_dir, tmp_path / "bad", images=False, only=["Q9999"])
    assert not (tmp_path / "bad").exists()  # nothing is created when the selection is wrong


def test_output_directory_must_not_exist(clip_dir, tmp_path):
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        sheets.build_sheets(clip_dir, tmp_path / "taken", images=False)


def test_missing_data_js_and_missing_clip(tmp_path):
    with pytest.raises(FileNotFoundError, match="data.js"):
        sheets.build_sheets(tmp_path, tmp_path / "out", images=False)
    write_js(tmp_path / "data.js", "GOLD", gold([question("Q0001", 2, 2)]))
    with pytest.raises(FileNotFoundError, match="Q0001.mp4"):
        sheets.build_sheets(tmp_path, tmp_path / "out", images=False)


def test_page_directory_with_symlinked_clips(clip_dir, tmp_path):
    page = tmp_path / "page"
    page.mkdir()
    (page / "clips").symlink_to(clip_dir / "clips", target_is_directory=True)
    (page / "data.js").write_text((clip_dir / "data.js").read_text(encoding="utf-8"), encoding="utf-8")
    assert sheets.build_sheets(page, tmp_path / "out", images=False) == sheets.build_sheets(clip_dir, tmp_path / "ref", images=False)


def test_data_js_inside_the_clips_folder(clip_dir, tmp_path):
    flat = tmp_path / "flat"
    flat.mkdir()
    for clip in (clip_dir / "clips").glob("*.mp4"):
        (flat / clip.name).symlink_to(clip)
    (flat / "data.js").write_text((clip_dir / "data.js").read_text(encoding="utf-8"), encoding="utf-8")  # still says clips/Q0001.mp4
    assert sheets.build_sheets(flat, tmp_path / "out", images=False) == sheets.build_sheets(clip_dir, tmp_path / "ref", images=False)


def test_too_short_clip_is_rejected(tmp_path):
    write_js(tmp_path / "data.js", "GOLD", gold([question("Q0001", 2, 2)]))
    make_clip(tmp_path / "clips" / "Q0001.mp4", frames=20)
    with pytest.raises(ValueError, match="frames"):
        sheets.build_sheets(tmp_path, tmp_path / "out", images=False)


def test_command_line(clip_dir, tmp_path, capsys):
    parser = argparse.ArgumentParser()
    sheets.add_parser(parser.add_subparsers(dest="command", required=True))
    ids = tmp_path / "ids.txt"
    ids.write_text("# only this one\nQ0002\n", encoding="utf-8")
    args = parser.parse_args(["sheets", "--clips", str(clip_dir), "--out", str(tmp_path / "cli"), "--no-images", "--only", str(ids), "--workers", "2"])
    assert args.func(args) == 0
    assert "questions=1 sheets=2" in capsys.readouterr().out
    assert [t["id"] for t in json.loads((tmp_path / "cli" / "task.json").read_text(encoding="utf-8"))["questions"]] == ["Q0002"]
    again = parser.parse_args(["sheets", "--page", str(clip_dir), "--out", str(tmp_path / "cli"), "--no-images"])  # --page is the old spelling
    with pytest.raises(SystemExit, match="already exists"):
        again.func(again)
