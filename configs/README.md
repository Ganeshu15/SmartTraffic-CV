# configs/

- `default.yaml` — global parameters (model, device, thresholds, tracker, aggregation interval). Added in Stage 2.
- `cameras/<camera_id>.yaml` — one file per camera/video: source path, ROI polygon,
  tripwires, lanes with their legal direction. Add a new camera by copying an existing file.
