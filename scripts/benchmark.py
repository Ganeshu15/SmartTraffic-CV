"""Benchmark detector sizes x input resolutions on one camera (Stage 2 baseline).

Writes one annotated video per combination plus a CSV / Markdown summary to outputs/eval/.

Usage:
    python scripts/benchmark.py --camera MVI_20011 --models n s m --imgsz 640 960
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess

from smarttraffic.config import load_config
from smarttraffic.pipeline import run


def chip_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", default="MVI_20011")
    ap.add_argument("--models", nargs="+", default=["n", "s", "m"], help="YOLO11 sizes")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640, 960])
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    rows = []
    for m in args.models:
        for sz in args.imgsz:
            overrides = {"model": {"weights": f"weights/yolo11{m}.pt", "imgsz": sz}}
            if args.no_video:
                overrides["output"] = {"save_video": False}
            cfg = load_config(args.camera, overrides=overrides)
            d = run(cfg, max_frames=args.max_frames, show_progress=False, use_db=False).to_dict()
            row = {
                "model": f"yolo11{m}", "imgsz": sz, "device": d["device"], "frames": d["frames"],
                "unique_tracks": d["unique_tracks"],
                "fps_end_to_end": d["fps_end_to_end"], "fps_detect_track": d["fps_detect_track"],
                **{f"ms_{k}": v for k, v in d["ms_per_frame"].items()},
                "video": d["video_path"],
            }
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("model", "imgsz", "unique_tracks", "fps_end_to_end",
                                                  "ms_detect")}))

    cfg = load_config(args.camera)
    out_dir = cfg.output_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"benchmark_{args.camera}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = [f"# Benchmark {args.camera} ({chip_name()}, device={rows[0]['device']})", "",
          "| model | imgsz | FPS end-to-end | FPS detect+track | detect ms/frame | unique track IDs |",
          "|---|---|---|---|---|---|"]
    md += [f"| {r['model']} | {r['imgsz']} | {r['fps_end_to_end']} | {r['fps_detect_track']} | "
           f"{r['ms_detect']} | {r['unique_tracks']} |" for r in rows]
    (out_dir / f"benchmark_{args.camera}.md").write_text("\n".join(md) + "\n")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
