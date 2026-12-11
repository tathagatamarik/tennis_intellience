"""Sensor-fusion interface and simulated demonstration (video-like vs wearable positions).

Video positions and wearable positions are not equivalent measurements: they differ in noise,
bias, dropouts and clock. Fusion here is a demonstration on simulated data only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FUSION_NOTE = ("Video positions and wearable positions are not equivalent measurements; they differ in noise, "
               "perspective bias, dropouts and clock. This fusion demo runs on a simulated baseline-rally drill.")


@dataclass
class FusionInput:
    """Inputs on their own clocks (seconds). Arrays may contain NaN for missing samples."""
    wear_t: np.ndarray
    wear_xy: np.ndarray
    video_t: np.ndarray
    video_xy: np.ndarray
    imu_features: pd.DataFrame | None = None
    biomech_features: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)


def resample(t: np.ndarray, xy: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Linear resample onto grid; gaps (NaN) stay NaN."""
    out = np.full((grid.size, 2), np.nan)
    ok = np.isfinite(xy).all(axis=1)
    if ok.sum() < 2:
        return out
    for k in range(2):
        out[:, k] = np.interp(grid, t[ok], xy[ok, k], left=np.nan, right=np.nan)
    # restore gaps: grid points whose nearest source sample is missing
    idx = np.clip(np.searchsorted(t, grid), 0, t.size - 1)
    out[~ok[idx]] = np.nan
    return out


def speed_from(xy: np.ndarray) -> np.ndarray:
    v = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    return np.concatenate([[np.nan], v])


def estimate_lag(sp_a: np.ndarray, sp_b: np.ndarray, max_lag: int = 10) -> int:
    """Lag (samples) that maximises the normalised cross-correlation of speed b against a.
    Positive lag means b's clock is ahead (b[t + lag] matches a[t])."""
    best, best_c = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        a = sp_a[max(0, -lag): sp_a.size - max(0, lag)]
        b = sp_b[max(0, lag): sp_b.size - max(0, -lag)]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            continue
        c = np.corrcoef(a[ok], b[ok])[0, 1]
        if c > best_c:
            best, best_c = lag, c
    return best


def kalman_fuse(z_wear: np.ndarray, z_video: np.ndarray, sigma_wear: float, sigma_video: float,
                q: float = 0.8, dt: float = 1.0) -> np.ndarray:
    """Constant-velocity Kalman filter per axis with two measurement sources (NaN = missing)."""
    n = z_wear.shape[0]
    out = np.full((n, 2), np.nan)
    F = np.array([[1, dt], [0, 1]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0.0]])
    for k in range(2):
        first = np.flatnonzero(np.isfinite(z_wear[:, k]))
        if first.size == 0:
            continue
        x = np.array([z_wear[first[0], k], 0.0])
        P = np.eye(2) * 10
        for i in range(n):
            x = F @ x
            P = F @ P @ F.T + Q
            for z, s in ((z_wear[i, k], sigma_wear), (z_video[i, k], sigma_video)):
                if np.isfinite(z):
                    S = H @ P @ H.T + s ** 2
                    K = P @ H.T / S
                    x = x + (K * (z - H @ x)).ravel()
                    P = (np.eye(2) - K @ H) @ P
            out[i, k] = x[0]
    return out


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    return float(np.sqrt(np.mean(np.sum((a[ok] - b[ok]) ** 2, axis=1)))) if ok.any() else float("nan")


def run_demo(fd: pd.DataFrame, sigma_wear: float = 0.3, sigma_video: float = 0.2, q: float = 20.0) -> dict:
    """Align video to the wearable clock by speed cross-correlation, fuse, and report RMSE vs simulated truth."""
    grid = fd["t"].to_numpy(float)
    dt = float(np.median(np.diff(grid))) if grid.size > 1 else 1.0
    truth = fd[["truth_x", "truth_y"]].to_numpy(float)
    wear = fd[["wear_x", "wear_y"]].to_numpy(float)
    vt = fd["video_t"].to_numpy(float)
    vxy = fd[["video_x", "video_y"]].to_numpy(float)
    v_raw = resample(vt, vxy, grid)                       # video on its own clock, no correction
    lag_samples = estimate_lag(speed_from(wear), speed_from(v_raw), max_lag=int(round(2.0 / dt)))
    lag_s = -lag_samples * dt                             # video clock ahead by lag_s seconds
    v_aligned = resample(vt - lag_s, vxy, grid)
    fused = kalman_fuse(wear, v_aligned, sigma_wear, sigma_video, q, dt)
    return {"lag_s": float(lag_s), "grid": grid, "truth": truth, "wear": wear, "video_raw": v_raw,
            "video_aligned": v_aligned, "fused": fused,
            "rmse": {"wearable_only": rmse(wear, truth), "video_unaligned": rmse(v_raw, truth),
                     "video_aligned": rmse(v_aligned, truth), "fused": rmse(fused, truth)},
            "video_dropout_pct": float(np.isnan(vxy).any(axis=1).mean() * 100)}
