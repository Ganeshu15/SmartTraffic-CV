"""Tracker tests on synthetic detections (no YOLO needed)."""

import numpy as np
import supervision as sv

from smarttraffic.config import TrackerConfig
from smarttraffic.track import Tracker


def _det(boxes: list[list[float]], cls: int = 2, conf: float = 0.9) -> sv.Detections:
    n = len(boxes)
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.full(n, conf, np.float32),
        class_id=np.full(n, cls, int),
    )


def test_moving_box_keeps_one_id() -> None:
    tr = Tracker(TrackerConfig())
    ids = set()
    for t in range(30):
        x = 100 + 5 * t
        out = tr.update(_det([[x, 200, x + 60, 240]]))
        if len(out):
            ids.update(out.tracker_id.tolist())
    assert ids == {1}


def test_two_objects_get_distinct_compact_ids_and_keep_class() -> None:
    tr = Tracker(TrackerConfig())
    out = None
    for t in range(10):
        out = tr.update(sv.Detections.merge([
            _det([[100 + 4 * t, 100, 160 + 4 * t, 140]], cls=2),
            _det([[500 - 4 * t, 300, 580 - 4 * t, 360]], cls=7),
        ]))
    assert sorted(out.tracker_id.tolist()) == [1, 2]
    assert sorted(out.class_id.tolist()) == [2, 7]


def test_empty_frames_are_handled() -> None:
    tr = Tracker(TrackerConfig())
    assert len(tr.update(sv.Detections.empty())) == 0
    tr.update(_det([[0, 0, 50, 50]]))
    assert len(tr.update(sv.Detections.empty())) == 0
