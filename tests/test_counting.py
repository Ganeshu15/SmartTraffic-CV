"""Tripwire counting, interval aggregation and storage tests on synthetic trajectories."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import supervision as sv

from smarttraffic.config import TripwireConfig
from smarttraffic.counting import IntervalAggregator, TripwireCounter
from smarttraffic.geometry import cross, segments_intersect
from smarttraffic.storage import Storage

CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# Horizontal line y=100 from x=0 to x=200, drawn left -> right: "to_right" = moving DOWN.
LINE = TripwireConfig(id="L", points=((0, 100), (200, 100)), to_right="down", to_left="up")


def _frame(tracks: list[tuple[int, float, float, int]]) -> sv.Detections:
    """tracks: (track_id, x, y_bottom, class_id) -> 20x20 boxes whose bottom-centre is (x, y)."""
    if not tracks:
        return sv.Detections.empty()
    xyxy = np.array([[x - 10, y - 20, x + 10, y] for _, x, y, _ in tracks], dtype=np.float32)
    return sv.Detections(
        xyxy=xyxy,
        confidence=np.full(len(tracks), 0.9, np.float32),
        class_id=np.array([c for *_, c in tracks]),
        tracker_id=np.array([t for t, *_ in tracks]),
    )


def _run(counter: TripwireCounter, frames: list[list[tuple[int, float, float, int]]]) -> list:
    events = []
    for i, f in enumerate(frames):
        events += counter.update(_frame(f), i, i / 25)
    return events


# --- geometry -------------------------------------------------------------------------

def test_cross_sign_matches_screen_right_hand_side() -> None:
    assert cross((0, 100), (200, 100), (50, 150)) > 0   # below a left->right line = right side
    assert cross((0, 100), (200, 100), (50, 50)) < 0


def test_segments_intersect() -> None:
    assert segments_intersect((50, 90), (50, 110), (0, 100), (200, 100))
    assert not segments_intersect((250, 90), (250, 110), (0, 100), (200, 100))  # beyond the segment end
    assert not segments_intersect((50, 80), (50, 100), (0, 100), (200, 100))    # only touches the line


# --- counting -------------------------------------------------------------------------

def test_downward_crossing_counted_once_with_direction() -> None:
    c = TripwireCounter([LINE], CLASSES)
    ev = _run(c, [[(1, 100, y, 2)] for y in range(60, 160, 10)])
    assert len(ev) == 1 and ev[0].direction == "down" and ev[0].class_name == "car"
    assert c.totals["L"]["down"]["car"] == 1 and sum(c.totals["L"]["up"].values()) == 0


def test_upward_crossing_gets_other_direction() -> None:
    c = TripwireCounter([LINE], CLASSES)
    ev = _run(c, [[(1, 100, y, 3)] for y in range(160, 50, -10)])
    assert [e.direction for e in ev] == ["up"]
    assert ev[0].class_name == "motorcycle"


def test_jitter_on_the_line_is_not_double_counted() -> None:
    c = TripwireCounter([LINE], CLASSES)
    ys = [90, 95, 105, 98, 103, 97, 106, 120]
    assert len(_run(c, [[(1, 100, y, 2)] for y in ys])) == 1


def test_parallel_motion_and_outside_segment_not_counted() -> None:
    c = TripwireCounter([LINE], CLASSES)
    parallel = [[(1, x, 80, 2)] for x in range(0, 200, 10)]
    outside = [[(2, 300, y, 2)] for y in range(60, 160, 10)]  # crosses y=100 but at x=300
    assert _run(c, parallel) == [] and _run(c, outside) == []


def test_class_is_majority_vote_over_track_history() -> None:
    c = TripwireCounter([LINE], CLASSES)
    # 5 frames "truck", 2 frames "car" (flicker), crossing happens on a "car" frame
    frames = [[(1, 100, y, 7)] for y in (40, 50, 60, 70, 80)] + [[(1, 100, 90, 2)], [(1, 100, 110, 2)]]
    ev = _run(c, frames)
    assert ev[0].class_name == "truck"


def test_two_vehicles_counted_independently() -> None:
    c = TripwireCounter([LINE], CLASSES)
    frames = [[(1, 50, y, 2), (2, 150, 200 - y, 5)] for y in range(60, 150, 10)]
    ev = _run(c, frames)
    assert sorted((e.track_id, e.direction) for e in ev) == [(1, "down"), (2, "up")]


# --- aggregation & storage -------------------------------------------------------------

def test_interval_aggregation_and_sqlite_roundtrip(tmp_path: Path) -> None:
    base = datetime(2026, 1, 1, 8, 0, tzinfo=timezone(timedelta(hours=7)))
    c = TripwireCounter([LINE], CLASSES)
    agg = IntervalAggregator(interval_s=10, base_time=base)
    # vehicle 1 crosses at ~t=0.2 s, vehicle 2 at ~t=12.2 s
    for i, y in enumerate(range(80, 130, 10)):
        for e in c.update(_frame([(1, 100, y, 2)]), i, i * 0.1):
            agg.add(e)
    closed_before = agg.pop_closed(5.0)
    for i, y in enumerate(range(80, 130, 10)):
        for e in c.update(_frame([(2, 100, y, 3)]), 300 + i, 12.0 + i * 0.1):
            agg.add(e)
    closed = agg.pop_closed(12.5)
    rest = agg.flush()

    assert closed_before == []                      # bucket 0 still open at t=5 s
    assert [(r.interval_start, r.class_name, r.count) for r in closed] == [(base, "car", 1)]
    assert [(r.interval_start, r.class_name) for r in rest] == [(base + timedelta(seconds=10), "motorcycle")]

    db = Storage(tmp_path / "t.db")
    run_id = db.start_run("CAM", "x.mp4", base, 10)
    db.upsert_counts(run_id, "CAM", 10, closed + rest)
    db.upsert_counts(run_id, "CAM", 10, closed)     # same bucket again -> counts add up
    rows = db.query("SELECT class_name, SUM(count) FROM counts WHERE run_id=? GROUP BY class_name", (run_id,))
    assert dict(rows) == {"car": 2, "motorcycle": 1}
    db.finish_run(run_id, frames=310)
    assert db.query("SELECT frames FROM runs WHERE run_id=?", (run_id,)) == [(310,)]
    db.close()
