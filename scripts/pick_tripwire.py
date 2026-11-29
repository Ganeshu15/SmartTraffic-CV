"""Pick tripwires and an ROI polygon by clicking on the first frame of a camera's source.

Interactive (opens an OpenCV window):
    python scripts/pick_tripwire.py --camera MVI_20011

    Keys:
      t   tripwire mode: click 2 points (p1 then p2). The arrow shows the "to_right" side.
      r   ROI mode: click polygon vertices, press c to close the polygon
      u   undo last point / last tripwire
      s   save: print a YAML snippet and write it to outputs/zones/<camera>.yaml
      q   quit

Preview only (no window; draws what is already in the camera YAML):
    python scripts/pick_tripwire.py --camera MVI_20011 --preview outputs/zones/MVI_20011.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from smarttraffic.annotate import draw_roi, draw_tripwire
from smarttraffic.config import load_config
from smarttraffic.sources import FrameSource

WIN = "pick_tripwire  [t]ripwire [r]oi [c]lose [u]ndo [s]ave [q]uit"


def first_frame(cfg) -> np.ndarray:
    src = cfg.source if cfg.is_stream else cfg.resolve(cfg.source)
    with FrameSource(src, fps=cfg.fps, max_frames=1) as s:
        return next(iter(s)).image


def render(base: np.ndarray, roi: list, roi_open: list, tripwires: list, pending: list, mode: str) -> np.ndarray:
    img = base.copy()
    if roi:
        draw_roi(img, roi)
    for tw in tripwires:
        draw_tripwire(img, tw["id"], tw["points"][0], tw["points"][1], tw["to_right"], tw["to_left"])
    for p in roi_open:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, (255, 0, 255), -1)
    if len(roi_open) > 1:
        cv2.polylines(img, [np.array(roi_open, np.int32)], False, (255, 0, 255), 1)
    for p in pending:
        cv2.circle(img, (int(p[0]), int(p[1])), 5, (0, 255, 0), -1)
    cv2.putText(img, f"mode: {mode}", (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def to_yaml(roi: list, tripwires: list) -> str:
    data: dict = {}
    if roi:
        data["roi"] = [[int(x), int(y)] for x, y in roi]
    if tripwires:
        data["tripwires"] = [
            {"id": t["id"], "points": [[int(x), int(y)] for x, y in t["points"]],
             "to_right": t["to_right"], "to_left": t["to_left"]}
            for t in tripwires
        ]
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", required=True)
    ap.add_argument("--preview", type=Path, help="only save an image of the configured zones and exit")
    args = ap.parse_args()

    cfg = load_config(args.camera)
    base = first_frame(cfg)
    roi = [tuple(p) for p in (cfg.roi or [])]
    tripwires = [t.model_dump() for t in cfg.tripwires]

    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), render(base, roi, [], tripwires, [], "preview"))
        print(f"saved {args.preview}")
        return

    state = {"mode": "tripwire", "pending": [], "roi_open": []}

    def on_click(event: int, x: int, y: int, *_: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state["mode"] == "tripwire":
            state["pending"].append((x, y))
            if len(state["pending"]) == 2:
                tripwires.append({"id": f"line_{len(tripwires) + 1}", "points": state["pending"],
                                  "to_right": "dir_a", "to_left": "dir_b"})
                print(f"tripwire line_{len(tripwires)}: {state['pending']}  (rename id/directions in YAML)")
                state["pending"] = []
        else:
            state["roi_open"].append((x, y))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_click)
    while True:
        cv2.imshow(WIN, render(base, roi, state["roi_open"], tripwires, state["pending"], state["mode"]))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("t"):
            state["mode"] = "tripwire"
        elif key == ord("r"):
            state["mode"], state["roi_open"] = "roi", []
        elif key == ord("c") and len(state["roi_open"]) >= 3:
            roi = list(state["roi_open"])
            state["roi_open"], state["mode"] = [], "tripwire"
        elif key == ord("u"):
            if state["pending"]:
                state["pending"].pop()
            elif state["roi_open"]:
                state["roi_open"].pop()
            elif tripwires:
                tripwires.pop()
        elif key == ord("s"):
            snippet = to_yaml(roi, tripwires)
            out = cfg.output_dir / "zones" / f"{cfg.camera_id}.yaml"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(snippet)
            print(f"\n# --- paste into configs/cameras/{cfg.camera_id}.yaml ---\n{snippet}# saved to {out}\n")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
