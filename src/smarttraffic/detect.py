"""YOLO vehicle detector (Ultralytics) returning ``supervision.Detections``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv
from ultralytics import YOLO

from smarttraffic.config import ModelConfig


def load_yolo(weights: Path) -> YOLO:
    """Load YOLO weights, downloading official ones into ``weights.parent`` if missing."""
    if not weights.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        weights.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(weights)
    return YOLO(str(weights))


class Detector:
    """Run YOLO on a frame and keep only the vehicle classes from the config."""

    def __init__(self, cfg: ModelConfig, weights_path: Path, device: str):
        self.cfg = cfg
        self.device = device
        self.model = load_yolo(weights_path)
        self.class_ids = sorted(cfg.classes)
        self.class_names = dict(cfg.classes)

    def __call__(self, image: np.ndarray) -> sv.Detections:
        result = self.model.predict(
            image,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=self.class_ids,
            agnostic_nms=self.cfg.agnostic_nms,
            device=self.device,
            verbose=False,
        )[0]
        return sv.Detections.from_ultralytics(result)

    def warmup(self, shape: tuple[int, int, int], n: int = 3) -> None:
        """Run a few dummy inferences so MPS kernel compilation is excluded from timing."""
        dummy = np.zeros(shape, dtype=np.uint8)
        for _ in range(n):
            self(dummy)
