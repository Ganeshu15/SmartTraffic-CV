"""2-D geometry helpers in image (pixel) coordinates: x to the right, y DOWN."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Point = tuple[float, float]


def cross(o: Point, a: Point, b: Point) -> float:
    """z-component of (a - o) x (b - o).

    In image coordinates (y down), a positive value means ``b`` lies to the RIGHT of the
    directed line o -> a as seen on screen (e.g. below a line drawn left-to-right).
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p: Point, q: Point, a: Point, b: Point) -> bool:
    """True if motion p -> q goes from one side of line a-b to the other, within the segment a-b.

    p and q must be strictly on opposite sides (merely touching the line is not a crossing);
    passing exactly through an endpoint of a-b still counts.
    """
    d1, d2 = cross(a, b, p), cross(a, b, q)
    d3, d4 = cross(p, q, a), cross(p, q, b)
    return d1 * d2 < 0 and d3 * d4 <= 0


def point_in_polygon(pt: Point, polygon: Sequence[Point]) -> bool:
    """True if ``pt`` is inside or on the border of ``polygon``."""
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


def anchor_points(xyxy: np.ndarray, anchor: str = "bottom_center") -> np.ndarray:
    """Reference point per box. ``bottom_center`` = where the vehicle touches the road,
    which is far less affected by perspective / box height than the box centre."""
    x = (xyxy[:, 0] + xyxy[:, 2]) / 2
    if anchor == "bottom_center":
        y = xyxy[:, 3]
    elif anchor == "center":
        y = (xyxy[:, 1] + xyxy[:, 3]) / 2
    else:
        raise ValueError(f"unknown anchor {anchor!r}")
    return np.stack([x, y], axis=1)
