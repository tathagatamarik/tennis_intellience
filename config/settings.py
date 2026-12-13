"""Central configuration: dataclass settings plus YAML threshold / scoring loaders."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "app.db"

MATCH_FORMATS = ("best_of_3", "short_sets")


@dataclass(frozen=True)
class SimulationSettings:
    default_seed: int = 42
    # best_of_3: standard sets to 6 with tiebreak at 6-6; short_sets: sets to 4 with tiebreak at 4-4 (faster demo)
    default_format: str = os.environ.get("TI_FORMAT", "best_of_3")
    history_days: int = 42
    reference_date: str = "2026-11-28"  # date of the selected match day (day 0); fixed for determinism
    squad_size: int = 8
    tracking_hz: int = 10
    imu_rate_hz: int = 200
    imu_window_half_s: float = 0.4
    imu_windows_per_stroke_type: int = 4
    full_res_training_sessions: int = 2


@dataclass(frozen=True)
class CVSettings:
    max_video_seconds: int = 300
    resize_long_side: int = 960
    frame_stride: int = 2
    max_processed_frames: int = 600
    confidence: float = 0.25
    max_upload_mb: int = 200
    weights_primary: str = "yolo11n.pt"
    weights_fallback: str = "yolov8n.pt"
    person_class: int = 0
    ball_class: int = 32


@dataclass(frozen=True)
class Settings:
    simulation: SimulationSettings = field(default_factory=SimulationSettings)
    cv: CVSettings = field(default_factory=CVSettings)


SETTINGS = Settings()


@lru_cache(maxsize=4)
def _load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_thresholds() -> dict[str, Any]:
    """Return a deep copy of config/thresholds.yaml (callers may mutate freely)."""
    return copy.deepcopy(_load_yaml("thresholds.yaml"))


def load_scoring() -> dict[str, Any]:
    """Return a deep copy of config/scoring.yaml."""
    return copy.deepcopy(_load_yaml("scoring.yaml"))


def thresholds_key(thresholds: dict[str, Any]) -> str:
    """Stable string key for a thresholds dict (used in cache keys)."""
    return json.dumps(thresholds, sort_keys=True, default=str)
