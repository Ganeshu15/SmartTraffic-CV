"""End-to-end pipeline: source -> YOLO -> ROI filter -> ByteTrack -> tripwire counting -> SQLite (+ video).

Usage (from the project root, env ``smarttraffic``):
    python -m smarttraffic.pipeline --camera MVI_20011
    python -m smarttraffic.pipeline --camera MVI_20011 --weights weights/yolo11n.pt --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv
from tqdm import tqdm

from smarttraffic.annotate import FrameAnnotator, VideoWriter, draw_hud, draw_roi, draw_tripwire
from smarttraffic.config import AppConfig, load_config
from smarttraffic.counting import IntervalAggregator, TripwireCounter
from smarttraffic.detect import Detector
from smarttraffic.device import get_device
from smarttraffic.geometry import anchor_points, point_in_polygon
from smarttraffic.sources import FrameSource
from smarttraffic.storage import Storage
from smarttraffic.track import Tracker

STAGES = ("read", "detect", "track", "count", "annotate", "write")
FLASH_FRAMES = 6  # frames a tripwire stays green after a crossing


@dataclass
class RunStats:
    camera_id: str
    weights: str
    imgsz: int
    device: str
    frames: int = 0
    unique_tracks: int = 0
    wall_s: float = 0.0
    stage_s: dict[str, float] = field(default_factory=lambda: {s: 0.0 for s in STAGES})
    video_path: str | None = None
    run_id: int | None = None
    counts: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)  # tripwire->direction->class->n

    @property
    def fps_end_to_end(self) -> float:
        return self.frames / self.wall_s if self.wall_s else 0.0

    @property
    def fps_detect_track(self) -> float:
        t = self.stage_s["detect"] + self.stage_s["track"]
        return self.frames / t if t else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fps_end_to_end"] = round(self.fps_end_to_end, 2)
        d["fps_detect_track"] = round(self.fps_detect_track, 2)
        d["ms_per_frame"] = {k: round(1000 * v / max(self.frames, 1), 2) for k, v in self.stage_s.items()}
        return d


def filter_roi(det: sv.Detections, roi: list[tuple[float, float]] | None, anchor: str) -> sv.Detections:
    """Keep detections whose anchor point lies inside the ROI polygon."""
    if not roi or len(det) == 0:
        return det
    pts = anchor_points(det.xyxy, anchor)
    keep = np.array([point_in_polygon(tuple(p), roi) for p in pts], dtype=bool)
    return det[keep]


def run(
    cfg: AppConfig,
    max_frames: int | None = None,
    show_progress: bool = True,
    use_db: bool = True,
) -> RunStats:
    """Run the pipeline on one camera config and return timing/counting statistics."""
    device = get_device(cfg.device)
    weights = cfg.resolve(cfg.model.weights)
    detector = Detector(cfg.model, weights, device)
    tracker = Tracker(cfg.tracker)
    annotator = FrameAnnotator(cfg.model.classes, cfg.output.trace_length)
    counter = TripwireCounter(cfg.tripwires, cfg.model.classes, cfg.counting.anchor)
    base_time = cfg.start_time or datetime.now().astimezone().replace(microsecond=0)
    aggregator = IntervalAggregator(cfg.counting.interval_s, base_time)

    src_path = cfg.source if cfg.is_stream else cfg.resolve(cfg.source)
    source = FrameSource(src_path, fps=cfg.fps, max_frames=max_frames)
    stats = RunStats(cfg.camera_id, weights.name, cfg.model.imgsz, device)

    writer = None
    if cfg.output.save_video:
        out = cfg.output_dir / "videos" / f"{cfg.camera_id}_{weights.stem}_{cfg.model.imgsz}.mp4"
        writer = VideoWriter(out, source.width, source.height, source.fps)
        stats.video_path = str(out)

    db: Storage | None = None
    run_id: int | None = None
    if use_db:
        db = Storage(cfg.resolve(cfg.storage.db))
        run_id = db.start_run(
            cfg.camera_id, str(src_path), base_time, cfg.counting.interval_s,
            model=weights.name, imgsz=cfg.model.imgsz, config=cfg.model_dump(mode="json"),
            video_path=stats.video_path,
        )
        stats.run_id = run_id

    def persist(rows: list, events: list) -> None:
        if db is not None and run_id is not None:
            db.add_crossings(run_id, cfg.camera_id, base_time, events)
            db.upsert_counts(run_id, cfg.camera_id, cfg.counting.interval_s, rows)

    detector.warmup((source.height, source.width, 3))
    seen_ids: set[int] = set()
    flash: Counter[str] = Counter()
    t_wall = time.perf_counter()
    t_prev = t_wall
    frames = tqdm(source, total=source.n_frames, disable=not show_progress, desc=cfg.camera_id, unit="f")
    try:
        for frame in frames:
            t0 = time.perf_counter()
            stats.stage_s["read"] += t0 - t_prev

            det = filter_roi(detector(frame.image), cfg.roi, cfg.counting.anchor)
            t1 = time.perf_counter()
            tracks = tracker.update(det)
            t2 = time.perf_counter()
            if tracks.tracker_id is not None:
                seen_ids.update(int(i) for i in tracks.tracker_id)

            events = counter.update(tracks, frame.index, frame.timestamp)
            for e in events:
                aggregator.add(e)
                flash[e.tripwire_id] = FLASH_FRAMES
            persist(aggregator.pop_closed(frame.timestamp), events)
            t3 = time.perf_counter()

            if writer is not None:
                img = frame.image.copy()
                draw_roi(img, cfg.roi)
                img = annotator(img, tracks)
                for tw in counter.tripwires:
                    per_dir = {d: sum(c.values()) for d, c in counter.totals[tw.id].items()}
                    draw_tripwire(img, tw.id, tw.p1, tw.p2, tw.to_right, tw.to_left, per_dir, flash[tw.id] > 0)
                draw_hud(img, [
                    f"{cfg.camera_id}  frame {frame.index}  t={frame.timestamp:5.1f}s",
                    f"{weights.stem}@{cfg.model.imgsz}  {device}  active={len(tracks)}  ids={len(seen_ids)}",
                ])
                cls_tot = counter.class_totals()
                draw_hud(img, ["counted"] + [f"{c:<10s} {cls_tot.get(c, 0):>4d}" for c in cfg.model.classes.values()],
                         corner="bottom_left")
                t4 = time.perf_counter()
                writer.write(img)
                t5 = time.perf_counter()
            else:
                t4 = t5 = t3
            for k in flash:
                flash[k] = max(0, flash[k] - 1)

            stats.stage_s["detect"] += t1 - t0
            stats.stage_s["track"] += t2 - t1
            stats.stage_s["count"] += t3 - t2
            stats.stage_s["annotate"] += t4 - t3
            stats.stage_s["write"] += t5 - t4
            stats.frames += 1
            t_prev = time.perf_counter()
    finally:
        source.release()
        if writer is not None:
            writer.close()
        persist(aggregator.flush(), [])
        if db is not None and run_id is not None:
            db.finish_run(run_id, stats.frames)
            db.close()
    stats.wall_s = time.perf_counter() - t_wall
    stats.unique_tracks = len(seen_ids)
    stats.counts = {tw: {d: dict(c) for d, c in dirs.items()} for tw, dirs in counter.totals.items()}
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="SmartTraffic CV pipeline")
    ap.add_argument("--camera", required=True, help="camera id (configs/cameras/<id>.yaml) or YAML path")
    ap.add_argument("--weights", help="override model.weights, e.g. weights/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, help="override model.imgsz")
    ap.add_argument("--device", help="override device (auto|mps|cpu)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true", help="do not write the annotated video")
    ap.add_argument("--no-db", action="store_true", help="do not write to the SQLite database")
    ap.add_argument("--stats-json", type=Path, help="write run statistics to this JSON file")
    args = ap.parse_args()

    overrides: dict[str, Any] = {}
    if args.weights:
        overrides.setdefault("model", {})["weights"] = args.weights
    if args.imgsz:
        overrides.setdefault("model", {})["imgsz"] = args.imgsz
    if args.device:
        overrides["device"] = args.device
    if args.no_video:
        overrides["output"] = {"save_video": False}

    cfg = load_config(args.camera, overrides=overrides)
    stats = run(cfg, max_frames=args.max_frames, use_db=not args.no_db)
    d = stats.to_dict()
    print(json.dumps({k: d[k] for k in ("run_id", "frames", "unique_tracks", "fps_end_to_end",
                                         "ms_per_frame", "counts", "video_path")}, indent=2))
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
