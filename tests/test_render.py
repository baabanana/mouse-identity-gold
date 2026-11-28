from argparse import Namespace

import cv2
import pytest

import synth
from conftest import HOUR, have_ffmpeg
from idgold import questions, render, segments
from idgold.fileio import read_js, read_json

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")


def build(tmp_path, video=True):
    record = synth.make_record(tmp_path, video=video, hour=HOUR)
    w = tmp_path / "work"
    segments.run(Namespace(record=record, hour=HOUR, frames=300, skip_frames=0, session=None, margin=8.0, margins=[], episode_gap=5, link_gap=15, gap_frames=90, gap_px=150.0, min_reads=5, lag=0.0, tags=None, exclude_tags=None, no_anchors=True, out=w / "segments"))
    questions.run(Namespace(segments=w / "segments", seed=1, slice=150, pad=30, label_frames=20, episode_gap=5, out=w / "questions"))
    return record, w


def args(record, w, out, **kw):
    base = dict(record=record, segments=w / "segments", questions=w / "questions", out=out, only=None, workers=1, batch=10, freeze=12, crop_pad=80, min_crop=220, size=640, crf=27, frame_size=1024)
    base.update(kw)
    return Namespace(**base)


def test_render_clips(tmp_path):
    record, w = build(tmp_path)
    assert render.run(args(record, w, w / "render")) == 0
    data = read_js(w / "render" / "data.js")
    key = read_json(w / "questions" / "questions_key.json")
    metrics = read_json(w / "render" / "metrics.json")
    assert metrics["videos_checked"] == 2 and metrics["video_mismatch"] == 0
    assert (w / "render" / "done").exists()
    for entry, q in zip(data["questions"], key["questions"]):
        assert "track" not in str(entry)  # the page data never carries track ids
        capture = cv2.VideoCapture(str(w / "render" / entry["clip"]))
        n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n == (q["hi"] - q["lo"] + 1) + 2 * 12
        assert entry["seconds"] == round(n / 30, 2)
        assert (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (640, 640)


def test_render_detects_changed_video(tmp_path):
    record, w = build(tmp_path)
    manifest = (record / "manifest.csv").read_text().splitlines()
    # corrupt the recorded sha256 of the first chunk
    head, first, *rest = manifest
    parts = first.split(",")
    parts[-1] = "0" * 64
    (record / "manifest.csv").write_text("\n".join([head, ",".join(parts), *rest]) + "\n")
    assert render.run(args(record, w, w / "render")) == 1
    assert read_json(w / "render" / "metrics.json")["video_mismatch"] == 1
    assert not (w / "render" / "done").exists()


def coloured_pixels(image, low=60):
    """Pixels with a clear hue: the coloured boxes and labels (the synthetic video and the white / grey boxes are grey)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return int(((hsv[..., 1] > low) & (hsv[..., 2] > 80)).sum())


def frames_of(path):
    capture = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, image = capture.read()
        if not ok:
            return out
        out.append(image)


def test_render_without_labels_keeps_the_frames_and_the_bars_but_no_colour(tmp_path):
    record, w = build(tmp_path)
    assert render.run(args(record, w, w / "with")) == 0
    assert render.run(args(record, w, w / "plain", no_labels=True)) == 0
    assert read_js(w / "with" / "data.js") == read_js(w / "plain" / "data.js")          # same clip list: the page data does not change
    assert "labels" not in read_json(w / "with" / "metrics.json")["config"]              # default config as before
    assert read_json(w / "plain" / "metrics.json")["config"]["labels"] is False
    for entry in read_js(w / "with" / "data.js")["questions"]:
        labelled, plain = frames_of(w / "with" / entry["clip"]), frames_of(w / "plain" / entry["clip"])
        assert len(labelled) == len(plain) > 0
        assert sum(coloured_pixels(image) > 50 for image in labelled) > 10, entry["id"]   # letters / numbers in colour
        assert max(coloured_pixels(image) for image in plain) == 0, entry["id"]            # none at all
        bar = lambda image: image[:20, :].mean() < 60 and image[:20, :].max() > 150        # black START / END bar, white word
        assert [bar(image) for image in labelled] == [bar(image) for image in plain]       # the bars stay, on the same frames
        assert any(bar(image) for image in plain)
