"""Frame annotation (boxes, labels, traces, HUD, ROI, tripwires) and an H.264 video writer."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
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


def draw_hud(image: np.ndarray, lines: list[str], corner: str = "top_left") -> None:
    """Draw a semi-transparent text panel in a corner (in place)."""
    pad, lh = 6, 18
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in lines) + 2 * pad
    h = lh * len(lines) + pad
    H, W = image.shape[:2]
    x0 = 0 if corner.endswith("left") else W - w
    y0 = 0 if corner.startswith("top") else H - h
    roi = image[y0:y0 + h, x0:x0 + w]
    image[y0:y0 + h, x0:x0 + w] = (roi * 0.4).astype(np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(image, t, (x0 + pad, y0 + pad + 12 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _pt(p: tuple[float, float]) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


@lru_cache(maxsize=8)
def _outside_mask(roi: tuple[tuple[float, float], ...], shape: tuple[int, int]) -> np.ndarray:
    """uint8 mask (255 = outside the ROI), cached because the ROI is fixed per camera."""
    mask = np.full(shape, 255, np.uint8)
    cv2.fillPoly(mask, [np.array([_pt(p) for p in roi], dtype=np.int32)], 0)
    return mask


def draw_roi(image: np.ndarray, roi: list[tuple[float, float]] | None, dim: float = 0.45) -> None:
    """Outline the region of interest and dim everything outside it by ``dim`` (in place)."""
    if not roi:
        return
    key = tuple((float(x), float(y)) for x, y in roi)
    outside = cv2.bitwise_and(image, image, mask=_outside_mask(key, image.shape[:2]))
    cv2.addWeighted(image, 1.0, outside, -dim, 0, dst=image)  # outside pixels -> (1 - dim) * value
    poly = np.array([_pt(p) for p in roi], dtype=np.int32)
    cv2.polylines(image, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)


def draw_tripwire(
    image: np.ndarray, tw_id: str, p1: tuple[float, float], p2: tuple[float, float],
    to_right: str, to_left: str, counts: dict[str, int] | None = None, flash: bool = False,
) -> None:
    """Draw a tripwire, an arrow pointing to its ``to_right`` side, and per-direction totals."""
    a, b = np.array(p1, float), np.array(p2, float)
    color = (0, 255, 0) if flash else (0, 215, 255)  # green flash on a crossing, otherwise yellow
    cv2.line(image, _pt(a), _pt(b), color, 3 if flash else 2, cv2.LINE_AA)
    for p in (a, b):
        cv2.circle(image, _pt(p), 4, color, -1, cv2.LINE_AA)
    d = b - a
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)  # right-hand normal in image coords
    mid = (a + b) / 2
    cv2.arrowedLine(image, _pt(mid), _pt(mid + 28 * n), color, 2, cv2.LINE_AA, tipLength=0.35)
    counts = counts or {}
    label = f"{tw_id}: {to_right}={counts.get(to_right, 0)}  {to_left}={counts.get(to_left, 0)}"
    (tw_w, tw_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ox, oy = mid - 22 * n - np.array([tw_w / 2, 0])  # centred on the side opposite to the arrow
    H, W = image.shape[:2]
    org = (int(np.clip(ox, 2, W - tw_w - 2)), int(np.clip(oy, tw_h + 2, H - 4)))
    x0, y0 = org[0] - 3, org[1] - tw_h - 4
    cv2.rectangle(image, (x0, y0), (org[0] + tw_w + 3, org[1] + 5), (20, 20, 20), -1)
    cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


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
