"""Tripwire counting per class & direction, plus time-interval aggregation.

A vehicle is counted when the segment between its previous and current anchor point
(bottom-centre of the box) crosses a tripwire segment. Each (track, tripwire) pair is
counted at most once, so a vehicle jittering on the line is not double counted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import supervision as sv

from smarttraffic.config import TripwireConfig
from smarttraffic.geometry import Point, anchor_points, cross, segments_intersect


@dataclass(frozen=True)
class CrossingEvent:
    track_id: int
    tripwire_id: str
    direction: str        # human-readable name from config (to_right / to_left)
    class_name: str       # majority-vote class of the track up to the crossing
    frame_index: int
    video_ts: float       # seconds since start of the source
    point: Point          # anchor position after crossing


class Tripwire:
    """A directed line segment p1 -> p2 with a name for each crossing direction.

    ``to_right`` = moving to the right-hand side of p1 -> p2 as seen on screen
    (for a line drawn left-to-right this means moving DOWN in the image).
    """

    def __init__(self, cfg: TripwireConfig):
        self.id = cfg.id
        self.p1: Point = tuple(cfg.points[0])
        self.p2: Point = tuple(cfg.points[1])
        self.to_right = cfg.to_right
        self.to_left = cfg.to_left

    def side(self, p: Point) -> float:
        """>0: right-hand side of p1 -> p2, <0: left-hand side, 0: exactly on the line."""
        return cross(self.p1, self.p2, p)

    def crossing_direction(self, prev: Point, curr: Point) -> str | None:
        """Direction name if prev -> curr crosses this tripwire, else None.

        ``prev`` should be the last position that was NOT exactly on the line, so that a
        vehicle whose anchor lands precisely on the line (90 -> 100 -> 110) is still counted.
        """
        if not segments_intersect(prev, curr, self.p1, self.p2):
            return None
        return self.to_right if cross(self.p1, self.p2, curr) > 0 else self.to_left

    @property
    def directions(self) -> tuple[str, str]:
        return self.to_right, self.to_left


class TripwireCounter:
    """Stateful counter fed with tracked detections frame by frame."""

    def __init__(
        self,
        tripwires: list[TripwireConfig],
        class_names: dict[int, str],
        anchor: str = "bottom_center",
        forget_after_frames: int = 300,
    ):
        self.tripwires = [Tripwire(t) for t in tripwires]
        self.class_names = class_names
        self.anchor = anchor
        self.forget_after = forget_after_frames
        # last anchor point strictly off each tripwire, per (track_id, tripwire_id)
        self._last_pt: dict[tuple[int, str], Point] = {}
        self._last_seen: dict[int, int] = {}
        self._votes: dict[int, Counter[int]] = defaultdict(Counter)
        self._counted: set[tuple[int, str]] = set()
        # running totals: tripwire_id -> direction -> class -> n
        self.totals: dict[str, dict[str, Counter[str]]] = {
            t.id: {d: Counter() for d in t.directions} for t in self.tripwires
        }

    def update(self, tracks: sv.Detections, frame_index: int, video_ts: float) -> list[CrossingEvent]:
        events: list[CrossingEvent] = []
        if len(tracks) and tracks.tracker_id is not None:
            pts = anchor_points(tracks.xyxy, self.anchor)
            for (x, y), tid, cid in zip(pts, tracks.tracker_id, tracks.class_id):
                tid, cur = int(tid), (float(x), float(y))
                self._votes[tid][int(cid)] += 1
                self._last_seen[tid] = frame_index
                for tw in self.tripwires:
                    key = (tid, tw.id)
                    if tw.side(cur) == 0:      # on the line: keep the previous off-line point
                        continue
                    prev = self._last_pt.get(key)
                    self._last_pt[key] = cur
                    if prev is None or key in self._counted:
                        continue
                    direction = tw.crossing_direction(prev, cur)
                    if direction is None:
                        continue
                    cls = self.class_names[self._votes[tid].most_common(1)[0][0]]
                    self._counted.add(key)
                    self.totals[tw.id][direction][cls] += 1
                    events.append(CrossingEvent(tid, tw.id, direction, cls, frame_index, video_ts, cur))
        if frame_index % 100 == 0:
            self._prune(frame_index)
        return events

    def _prune(self, frame_index: int) -> None:
        """Drop per-track state of tracks unseen for a long time (keeps memory bounded on streams)."""
        stale = [t for t, f in self._last_seen.items() if frame_index - f > self.forget_after]
        for t in stale:
            self._last_seen.pop(t, None)
            self._votes.pop(t, None)
        if stale:
            s = set(stale)
            self._counted = {k for k in self._counted if k[0] not in s}
            self._last_pt = {k: v for k, v in self._last_pt.items() if k[0] not in s}

    def class_totals(self) -> Counter[str]:
        """Total crossings per class over all tripwires and directions."""
        out: Counter[str] = Counter()
        for dirs in self.totals.values():
            for c in dirs.values():
                out.update(c)
        return out


@dataclass(frozen=True)
class CountRow:
    interval_start: datetime
    tripwire_id: str
    direction: str
    class_name: str
    count: int


class IntervalAggregator:
    """Bucket crossing events into fixed intervals of wall-clock time.

    ``base_time`` maps video time 0 to a real timestamp (from config ``start_time``,
    or the moment the run started), so every row has an absolute time for the dashboard.
    """

    def __init__(self, interval_s: int, base_time: datetime):
        self.interval_s = interval_s
        self.base_time = base_time
        self._buckets: dict[int, Counter[tuple[str, str, str]]] = defaultdict(Counter)

    def bucket_index(self, video_ts: float) -> int:
        return int(video_ts // self.interval_s)

    def bucket_start(self, idx: int) -> datetime:
        return self.base_time + timedelta(seconds=idx * self.interval_s)

    def add(self, ev: CrossingEvent) -> None:
        self._buckets[self.bucket_index(ev.video_ts)][(ev.tripwire_id, ev.direction, ev.class_name)] += 1

    def pop_closed(self, video_ts: float) -> list[CountRow]:
        """Return and remove rows for intervals that ended before ``video_ts``."""
        current = self.bucket_index(video_ts)
        return self._pop([i for i in self._buckets if i < current])

    def flush(self) -> list[CountRow]:
        """Return and remove all remaining rows (call at end of stream)."""
        return self._pop(list(self._buckets))

    def _pop(self, idxs: list[int]) -> list[CountRow]:
        rows = []
        for i in sorted(idxs):
            for (tw, d, c), n in sorted(self._buckets.pop(i).items()):
                rows.append(CountRow(self.bucket_start(i), tw, d, c, n))
        return rows

