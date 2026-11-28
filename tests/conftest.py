import shutil
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth  # noqa: E402

HOUR = "2026-01-01_10h"


def have_ffmpeg() -> bool:
    try:
        from idgold.tools import ffmpeg_exe

        return bool(ffmpeg_exe()) and shutil.which(ffmpeg_exe()) is not None or Path(ffmpeg_exe()).exists()
    except RuntimeError:
        return False


@pytest.fixture
def record(tmp_path: Path) -> Path:
    return synth.make_record(tmp_path, video=False, hour=HOUR)


@pytest.fixture
def work(tmp_path: Path, record: Path) -> Path:
    """Segments + questions + scenes + frames for the synthetic record."""
    from idgold import frames, questions, scenes, segments

    w = tmp_path / "work"
    segments.run(Namespace(record=record, hour=HOUR, frames=300, skip_frames=0, session=None, margin=8.0, margins=[0.0], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=0.0, tags=None, exclude_tags="T99", no_anchors=False, out=w / "segments"))
    questions.run(Namespace(segments=w / "segments", seed=3, slice=150, pad=30, label_frames=20, episode_gap=5, out=w / "questions"))
    scenes.run(Namespace(record=record, segments=w / "segments", questions=w / "questions", region_groups=None, out=w / "scenes"))
    frames.run(Namespace(segments=w / "segments", questions=w / "questions", size=640, frame_size=1024, out=w / "frames"))
    return w
