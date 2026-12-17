"""Configuration loader for traffic_ai (config.yaml + .env)."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_env(env_path: Path | None = None) -> None:
    """Load environment variables from .env if present without overriding OS env."""
    target = env_path or (PROJECT_ROOT / ".env")
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    load_env()
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def resolve_device(requested: str = "auto") -> str:
    """Detect CUDA GPU and fall back cleanly to CPU."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return req


def seconds_to_processed_frames(seconds: float, fps: float, stride: int = 1, minimum: int = 1) -> int:
    """Convert a duration in seconds to processed frames given video FPS and frame stride."""
    effective_fps = max(0.1, float(fps) / max(1, int(stride)))
    return max(minimum, int(math.ceil(float(seconds) * effective_fps)))


def get_ffmpeg_exe() -> str:
    """Return system ffmpeg binary or imageio-ffmpeg bundled executable."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg executable not found on PATH and imageio-ffmpeg unavailable") from exc


def get_database_url() -> str:
    """Return DATABASE_URL from environment, normalizing relative SQLite paths."""
    load_env()
    raw = os.getenv("DATABASE_URL", "sqlite:///./data/traffic_ai.db").strip()
    if raw.startswith("sqlite:///./") or raw.startswith("sqlite:///data/"):
        rel = raw.replace("sqlite:///", "", 1).lstrip("./")
        abs_path = (PROJECT_ROOT / rel).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return raw


def get_reviewer_password() -> str:
    """Return configured reviewer password for the Verification page (empty if unset)."""
    load_env()
    return os.getenv("REVIEWER_PASSWORD", "").strip()


def ensure_directories(cfg: dict[str, Any] | None = None) -> None:
    """Ensure all configured data, reports, and model directories exist."""
    config = cfg or load_config()
    paths = config.get("paths", {})
    for key in (
        "uploads_dir",
        "evidence_images_dir",
        "evidence_clips_dir",
        "evidence_plates_dir",
        "evidence_records_dir",
        "annotated_outputs_dir",
        "reports_dir",
    ):
        val = paths.get(key)
        if val:
            resolve_path(val).mkdir(parents=True, exist_ok=True)

    cache_dir = config.get("models", {}).get("cache_dir", "models")
    resolve_path(cache_dir).mkdir(parents=True, exist_ok=True)
