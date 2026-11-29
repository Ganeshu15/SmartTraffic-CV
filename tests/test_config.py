"""Config loading / merging tests."""

from pathlib import Path

from smarttraffic.config import deep_merge, load_config


def test_deep_merge_overrides_nested_keys_only() -> None:
    base = {"model": {"weights": "a.pt", "imgsz": 640}, "device": "auto"}
    out = deep_merge(base, {"model": {"imgsz": 960}})
    assert out == {"model": {"weights": "a.pt", "imgsz": 960}, "device": "auto"}
    assert base["model"]["imgsz"] == 640  # original untouched


def test_camera_yaml_merges_on_default(tmp_path: Path) -> None:
    default = tmp_path / "default.yaml"
    default.write_text("model:\n  imgsz: 640\n  conf: 0.1\n")
    cam = tmp_path / "cam.yaml"
    cam.write_text("camera_id: X\nsource: video.mp4\nmodel:\n  imgsz: 1280\n")
    cfg = load_config(cam, default_path=default)
    assert cfg.camera_id == "X"
    assert cfg.model.imgsz == 1280 and cfg.model.conf == 0.1
    assert cfg.model.classes[3] == "motorcycle"  # pydantic default


def test_repo_camera_config_is_valid() -> None:
    cfg = load_config("MVI_20011")
    assert cfg.resolve(cfg.source).name == "MVI_20011.mp4"
