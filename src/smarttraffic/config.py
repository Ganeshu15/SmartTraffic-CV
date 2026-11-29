"""Configuration loading: default.yaml deep-merged with a per-camera YAML, validated by pydantic."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
CAMERAS_DIR = PROJECT_ROOT / "configs" / "cameras"


class ModelConfig(BaseModel):
    weights: str = "weights/yolo11s.pt"
    imgsz: int = 960
    conf: float = 0.1
    iou: float = 0.7
    agnostic_nms: bool = True
    classes: dict[int, str] = Field(
        default_factory=lambda: {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    )


class TrackerConfig(BaseModel):
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True


class OutputConfig(BaseModel):
    dir: str = "outputs"
    save_video: bool = True
    trace_length: int = 30


class TripwireConfig(BaseModel):
    """Directed segment points[0] -> points[1] (pixels).

    ``to_right``: name of the direction for vehicles crossing to the right-hand side of the
    arrow as seen on screen (for a line drawn left-to-right: moving DOWN the image).
    """

    id: str
    points: tuple[tuple[float, float], tuple[float, float]]
    to_right: str = "dir_a"
    to_left: str = "dir_b"


class CountingConfig(BaseModel):
    interval_s: int = 60                                   # aggregation bucket length
    anchor: Literal["bottom_center", "center"] = "bottom_center"


class StorageConfig(BaseModel):
    db: str = "outputs/db/smarttraffic.db"


class AppConfig(BaseModel):
    """Full, merged configuration for one camera run."""

    camera_id: str
    name: str = ""
    source: str
    fps: float | None = None
    # Real time of video t=0 (for historical data). None -> time the run starts.
    start_time: datetime | None = None
    device: str = "auto"
    # Detections whose anchor point is outside this polygon are dropped before tracking.
    roi: list[tuple[float, float]] | None = None
    tripwires: list[TripwireConfig] = Field(default_factory=list)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    counting: CountingConfig = Field(default_factory=CountingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def resolve(self, path: str) -> Path:
        """Resolve a config path relative to the project root (URLs are returned unchanged)."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def is_stream(self) -> bool:
        return "://" in self.source

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.output.dir)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def camera_config_path(camera: str | Path) -> Path:
    """Accept a camera id (``MVI_20011``) or a path to a YAML file."""
    p = Path(camera)
    if p.suffix in {".yaml", ".yml"}:
        return p if p.is_absolute() else (Path.cwd() / p)
    return CAMERAS_DIR / f"{camera}.yaml"


def load_config(
    camera: str | Path,
    default_path: Path = DEFAULT_CONFIG,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load default + camera YAML (+ optional programmatic overrides) into an ``AppConfig``."""
    data = _read_yaml(default_path) if default_path.exists() else {}
    data = deep_merge(data, _read_yaml(camera_config_path(camera)))
    if overrides:
        data = deep_merge(data, overrides)
    return AppConfig.model_validate(data)
