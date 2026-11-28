"""Crop shared by the clips, the per-frame boxes and the stills."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

FRAME_SIZE = 1024  # camera frame side in px (record.json coordinate_space)
CLIP_SIZE = 640  # rendered clip side in px
MIN_CROP = 220
CROP_PAD = 80


def rows_by_frame(tracks: pd.DataFrame) -> dict[int, list]:
    by_frame: dict[int, list] = defaultdict(list)
    for row in tracks.itertuples(index=False):
        by_frame[int(row.frame_id)].append(row)
    return by_frame


def crop_of(question: dict, by_frame: dict, min_crop: int = MIN_CROP, crop_pad: int = CROP_PAD, frame_size: int = FRAME_SIZE) -> tuple[int, int, int]:
    """Square crop (x0, y0, side) around every box centre of the question's group over its frames."""
    group = set(question["group"])
    points = [(row.cx, row.cy) for frame in range(question["lo"], question["hi"] + 1) for row in by_frame.get(frame, ()) if row.track_id in group]
    if not points:
        raise ValueError(f"{question.get('id')}: no track rows")
    xs, ys = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    side = int(min(frame_size, max(min_crop, max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * crop_pad)))
    x0 = int(np.clip((xs.max() + xs.min()) / 2 - side / 2, 0, frame_size - side))
    y0 = int(np.clip((ys.max() + ys.min()) / 2 - side / 2, 0, frame_size - side))
    return x0, y0, side
