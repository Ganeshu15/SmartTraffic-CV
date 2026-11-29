"""Frame annotation (boxes, labels, traces, HUD) and an H.264 video writer."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

# One fixed colour per system class (BGR-agnostic: supervision handles RGB->BGR).
CLASS_COLORS: dict[str, str] = {
    "car": "#3B82F6",         # blue
    "motorcycle": "#F59E0B",  # amber
    "bus": "#10B981",         # green
    "truck": "#EF4444",       # red
}


class FrameAnnotator:
    """Draw tracked vehicles: box coloured by class, label ``#id class conf``, short trajectory."""

    def __init__(self, class_names: dict[int, str], trace_length: int = 30):
        self.class_names = class_names
        ids = sorted(class_names)
        # Map COCO class id -> palette index so colours are stable per class.
        self._palette_idx = {cid: i for i, cid in enumerate(ids)}
        palette = sv.ColorPalette.from_hex([CLASS_COLORS.get(class_names[c], "#A855F7") for c in ids])
        self.box = sv.BoxAnnotator(color=palette, thickness=2, color_lookup=sv.ColorLookup.CLASS)
        self.label = sv.LabelAnnotator(
            color=palette, text_scale=0.4, text_padding=3, color_lookup=sv.ColorLookup.CLASS
        )
        self.trace = sv.TraceAnnotator(
            color=palette, trace_length=trace_length, thickness=2,
            position=sv.Position.BOTTOM_CENTER, color_lookup=sv.ColorLookup.CLASS,
        )

    def __call__(self, image: np.ndarray, det: sv.Detections, hud: list[str] | None = None) -> np.ndarray:
        out = image.copy()
        if len(det):
            d = det[:]
            d.class_id = np.array([self._palette_idx[int(c)] for c in det.class_id])
            labels = [
                f"#{tid} {self.class_names[int(c)]} {conf:.2f}"
                for tid, c, conf in zip(det.tracker_id, det.class_id, det.confidence)
            ]
            out = self.trace.annotate(out, d)
            out = self.box.annotate(out, d)
            out = self.label.annotate(out, d, labels=labels)
        if hud:
            draw_hud(out, hud)
        return out


def draw_hud(image: np.ndarray, lines: list[str]) -> None:
    """Draw a semi-transparent text panel in the top-left corner (in place)."""
    pad, lh = 6, 18
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in lines) + 2 * pad
    h = lh * len(lines) + pad
    roi = image[0:h, 0:w]
    image[0:h, 0:w] = (roi * 0.4).astype(np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(image, t, (pad, pad + 12 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


class VideoWriter:
    """Write BGR frames to an H.264 MP4 via an ffmpeg pipe.

    H.264 (yuv420p + faststart) plays in browsers, so the Streamlit dashboard can show it
    directly; OpenCV's default ``mp4v`` codec does not play in browsers.
    Falls back to OpenCV ``mp4v`` if ffmpeg is not installed.
    """

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int = 23):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self._cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, image: np.ndarray) -> None:
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(image).tobytes())
        else:
            self._cv.write(image)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
        elif self._cv is not None:
            self._cv.release()
