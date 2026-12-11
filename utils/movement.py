"""Court-movement kinematics shared by the simulator (to summarise unstored matches) and analytics.

Pure numpy: positions sampled at a fixed rate inside a point; points are processed independently
(movement between points is not tracked).
"""
from __future__ import annotations

import numpy as np


def kinematics(x: np.ndarray, y: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (speed m/s, acceleration m/s^2, step distance m) for one continuous position track."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        z = np.zeros(n)
        return z, z.copy(), z.copy()
    dt = 1.0 / hz
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    speed = np.hypot(vx, vy)
    accel = np.gradient(speed, dt)
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    return speed, accel, step


def runs(mask: np.ndarray, hz: float, min_duration_s: float, merge_gap_s: float) -> list[tuple[int, int]]:
    """Index ranges [start, end) of True runs lasting >= min_duration_s; gaps shorter than merge_gap_s merged."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    merged: list[list[int]] = []
    gap = int(round(merge_gap_s * hz))
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_n = max(1, int(round(min_duration_s * hz)))
    return [(s, e) for s, e in merged if e - s >= min_n]


def high_intensity_moves(speed: np.ndarray, accel: np.ndarray, hz: float, hi_speed: float, hi_accel: float,
                         min_duration_s: float, merge_gap_s: float) -> int:
    mask = (np.asarray(speed) >= hi_speed) | (np.abs(np.asarray(accel)) >= hi_accel)
    return len(runs(mask, hz, min_duration_s, merge_gap_s))


def zone_distance(speed: np.ndarray, step: np.ndarray, zones: list[dict]) -> dict[str, float]:
    """Distance (m) per speed zone; zones are ordered dicts {name, max}."""
    out, lo = {}, -1.0
    for z in zones:
        m = (speed > lo) & (speed <= z["max"])
        out[z["name"]] = float(np.sum(step[m]))
        lo = z["max"]
    return out
