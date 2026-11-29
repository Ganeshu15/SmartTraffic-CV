"""Unified frame source: video file, folder of frames (UA-DETRAC style), or network stream."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Frame:
    index: int            # 0-based frame index
    timestamp: float      # seconds since start of the source
    image: np.ndarray     # BGR, HxWx3


class FrameSource:
    """Iterate over frames of a video file, an image folder, or a stream URL.

    Args:
        source: path to a video / folder, or a URL (``rtsp://``, ``http://`` ...).
        fps: frame rate override. Required for folders (defaults to 25, UA-DETRAC's rate).
        max_frames: stop after this many frames (None = all).
    """

    def __init__(self, source: str | Path, fps: float | None = None, max_frames: int | None = None):
        self.source = str(source)
        self.max_frames = max_frames
        self._files: list[Path] | None = None
        self._cap: cv2.VideoCapture | None = None

        path = Path(self.source)
        if "://" not in self.source and path.is_dir():
            self._files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self._files:
                raise FileNotFoundError(f"no images in {path}")
            first = cv2.imread(str(self._files[0]))
            self.height, self.width = first.shape[:2]
            self.fps = fps or 25.0
            self.n_frames: int | None = len(self._files)
        else:
            if "://" not in self.source and not path.exists():
                raise FileNotFoundError(self.source)
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError(f"cannot open source {self.source}")
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = fps or self._cap.get(cv2.CAP_PROP_FPS) or 25.0
            n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.n_frames = n if n > 0 else None  # streams report 0 / -1

        if self.max_frames is not None and self.n_frames is not None:
            self.n_frames = min(self.n_frames, self.max_frames)

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        while self.max_frames is None or i < self.max_frames:
            if self._files is not None:
                if i >= len(self._files):
                    break
                img = cv2.imread(str(self._files[i]))
            else:
                ok, img = self._cap.read()
                if not ok:
                    break
            yield Frame(index=i, timestamp=i / self.fps, image=img)
            i += 1

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
