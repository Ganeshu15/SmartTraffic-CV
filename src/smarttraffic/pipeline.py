"""End-to-end pipeline: source -> YOLO -> ByteTrack -> annotate -> (video).

Usage (from the project root, env ``smarttraffic``):
    python -m smarttraffic.pipeline --camera MVI_20011
    python -m smarttraffic.pipeline --camera MVI_20011 --weights weights/yolo11n.pt --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from smarttraffic.annotate import FrameAnnotator, VideoWriter
from smarttraffic.config import AppConfig, load_config
from smarttraffic.detect import Detector
from smarttraffic.device import get_device
from smarttraffic.sources import FrameSource
from smarttraffic.track import Tracker

STAGES = ("read", "detect", "track", "annotate", "write")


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


def run(cfg: AppConfig, max_frames: int | None = None, show_progress: bool = True) -> RunStats:
    """Run the pipeline on one camera config and return timing/tracking statistics."""
    device = get_device(cfg.device)
    weights = cfg.resolve(cfg.model.weights)
    detector = Detector(cfg.model, weights, device)
    tracker = Tracker(cfg.tracker)
    annotator = FrameAnnotator(cfg.model.classes, cfg.output.trace_length)

    src_path = cfg.source if cfg.is_stream else cfg.resolve(cfg.source)
    source = FrameSource(src_path, fps=cfg.fps, max_frames=max_frames)
    stats = RunStats(cfg.camera_id, weights.name, cfg.model.imgsz, device)

    writer = None
    if cfg.output.save_video:
        out = cfg.output_dir / "videos" / f"{cfg.camera_id}_{weights.stem}_{cfg.model.imgsz}.mp4"
        writer = VideoWriter(out, source.width, source.height, source.fps)
        stats.video_path = str(out)

    detector.warmup((source.height, source.width, 3))
    seen_ids: set[int] = set()
    t_wall = time.perf_counter()
    t_prev = t_wall
    frames = tqdm(source, total=source.n_frames, disable=not show_progress, desc=cfg.camera_id, unit="f")
    try:
        for frame in frames:
            t0 = time.perf_counter()
            stats.stage_s["read"] += t0 - t_prev

            det = detector(frame.image)
            t1 = time.perf_counter()
            tracks = tracker.update(det)
            t2 = time.perf_counter()
            if tracks.tracker_id is not None:
                seen_ids.update(int(i) for i in tracks.tracker_id)

            if writer is not None:
                hud = [
                    f"{cfg.camera_id}  frame {frame.index}  t={frame.timestamp:5.1f}s",
                    f"{weights.stem}@{cfg.model.imgsz}  {device}  active={len(tracks)}  ids={len(seen_ids)}",
                ]
                img = annotator(frame.image, tracks, hud)
                t3 = time.perf_counter()
                writer.write(img)
                t4 = time.perf_counter()
            else:
                t3 = t4 = t2

            stats.stage_s["detect"] += t1 - t0
            stats.stage_s["track"] += t2 - t1
            stats.stage_s["annotate"] += t3 - t2
            stats.stage_s["write"] += t4 - t3
            stats.frames += 1
            t_prev = time.perf_counter()
    finally:
        source.release()
        if writer is not None:
            writer.close()
    stats.wall_s = time.perf_counter() - t_wall
    stats.unique_tracks = len(seen_ids)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="SmartTraffic CV pipeline")
    ap.add_argument("--camera", required=True, help="camera id (configs/cameras/<id>.yaml) or YAML path")
    ap.add_argument("--weights", help="override model.weights, e.g. weights/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, help="override model.imgsz")
    ap.add_argument("--device", help="override device (auto|mps|cpu)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true", help="do not write the annotated video")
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
    stats = run(cfg, max_frames=args.max_frames)
    d = stats.to_dict()
    print(json.dumps({k: d[k] for k in ("frames", "unique_tracks", "fps_end_to_end", "fps_detect_track",
                                         "ms_per_frame", "video_path")}, indent=2))
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
