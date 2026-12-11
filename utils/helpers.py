"""Small shared helpers (no Streamlit, no simulation imports)."""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pandas as pd


def frame_hash(frames: Iterable[pd.DataFrame]) -> str:
    """SHA-256 over the CSV serialisation of the given frames."""
    h = hashlib.sha256()
    for f in frames:
        h.update(f.to_csv(index=False).encode("utf-8"))
    return h.hexdigest()


def piecewise_score(value: float, good: float, poor: float) -> float:
    """Linear map: good -> 100, poor -> 0, clipped to [0, 100]. Works for good < poor and good > poor."""
    if value is None or not np.isfinite(value):
        return float("nan")
    frac = (value - poor) / (good - poor)
    return float(np.clip(frac * 100.0, 0.0, 100.0))


def cv(x) -> float:
    """Coefficient of variation (SD / |mean|); NaN for fewer than 3 values."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 3 or abs(a.mean()) < 1e-12:
        return float("nan")
    return float(a.std(ddof=1) / abs(a.mean()))


def pct(num: float, den: float) -> float:
    return float(100.0 * num / den) if den else float("nan")


def fmt_num(v: float, nd: int = 0) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:,.{nd}f}"
