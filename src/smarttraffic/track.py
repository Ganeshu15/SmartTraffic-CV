"""ByteTrack multi-object tracker (Ultralytics implementation) on ``supervision.Detections``.

``supervision`` >= 0.32 no longer ships ByteTrack, so we drive Ultralytics' ``BYTETracker``
directly. Detection and tracking stay decoupled: any detector producing ``sv.Detections`` works.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import supervision as sv
from ultralytics.trackers.byte_tracker import BYTETracker

from smarttraffic.config import TrackerConfig


class _BoxesView:
    """Minimal ``ultralytics.Boxes``-like view (``xywh``, ``conf``, ``cls``) that BYTETracker expects."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: np.ndarray) -> _BoxesView:
        return _BoxesView(self.xywh[idx], self.conf[idx], self.cls[idx])

    @classmethod
    def from_detections(cls, det: sv.Detections) -> _BoxesView:
        xyxy = det.xyxy.astype(np.float32)
        xywh = np.empty_like(xyxy)
        xywh[:, 0] = (xyxy[:, 0] + xyxy[:, 2]) / 2
        xywh[:, 1] = (xyxy[:, 1] + xyxy[:, 3]) / 2
        xywh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
        xywh[:, 3] = xyxy[:, 3] - xyxy[:, 1]
        conf = det.confidence if det.confidence is not None else np.ones(len(det), np.float32)
        return cls(xywh, conf.astype(np.float32), det.class_id.astype(np.float32))


class Tracker:
    """Assign persistent ``tracker_id`` values to per-frame detections.

    Ultralytics' ByteTrack also spends IDs on tentative (never confirmed) tracks, so raw IDs
    have gaps. We remap confirmed tracks to compact IDs 1, 2, 3, ... in order of appearance.
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self._bt = BYTETracker(SimpleNamespace(**cfg.model_dump()))
        self._id_map: dict[int, int] = {}

    def _compact(self, raw_ids: np.ndarray) -> np.ndarray:
        return np.array([self._id_map.setdefault(int(r), len(self._id_map) + 1) for r in raw_ids], dtype=int)

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Return the tracked subset of ``detections`` with Kalman-filtered boxes and ``tracker_id`` set."""
        if len(detections) == 0:
            self._bt.update(_BoxesView(np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.float32)))
            return sv.Detections.empty()
        tracks = self._bt.update(_BoxesView.from_detections(detections))
        if len(tracks) == 0:
            return sv.Detections.empty()
        # rows: [x1, y1, x2, y2, track_id, score, cls, det_idx]
        idx = tracks[:, 7].astype(int)
        out = detections[idx]
        out.xyxy = tracks[:, :4].astype(np.float32)
        out.tracker_id = self._compact(tracks[:, 4])
        return out

    def reset(self) -> None:
        self._bt.reset()
        self._id_map.clear()
