"""Shared fixtures: bundles are built once per (seed, scenario) for the whole test session."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import load_scoring, load_thresholds  # noqa: E402
from core.data_bundle import build_simulated_bundle  # noqa: E402


@lru_cache(maxsize=16)
def get_bundle(scenario: str = "baseline", seed: int = 42, fmt: str = "best_of_3"):
    return build_simulated_bundle(seed, scenario, fmt)


@pytest.fixture(scope="session")
def bundle():
    return get_bundle()


@pytest.fixture(scope="session")
def thresholds():
    return load_thresholds()


@pytest.fixture(scope="session")
def scoring():
    return load_scoring()
