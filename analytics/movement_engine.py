"""Court movement from in-point tracking (10 Hz): distance, speed zones, high-intensity movements, positioning."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import COURT_LENGTH, COURT_WIDTH
from utils.movement import high_intensity_moves, zone_distance


def match_tracking(tracking: pd.DataFrame, session_id: str, player_id: str, who: str = "player") -> pd.DataFrame:
    t = tracking
    if t.empty:
        return t
    m = (t["session_id"].astype(str) == session_id) & (t["player_id"].astype(str) == player_id) & (t["who"].astype(str) == who)
    return t[m]


def movement_summary(tr: pd.DataFrame, thresholds: dict, hz: float) -> dict:
    if tr.empty:
        return {}
    mv = thresholds["movement"]
    hi = 0
    for _, g in tr.groupby("point_id", observed=True, sort=False):
        hi += high_intensity_moves(g["speed_ms"].to_numpy(), g["accel_ms2"].to_numpy(), hz, mv["hi_speed_ms"],
                                   mv["hi_accel_ms2"], mv["min_duration_s"], mv["merge_gap_s"])
    n_pts = tr["point_id"].nunique()
    dist = float(tr["dist_m"].sum())
    zones = zone_distance(tr["speed_ms"].to_numpy(), tr["dist_m"].to_numpy(), mv["zones"])
    return {"Distance (m)": dist, "Distance per point (m)": dist / max(n_pts, 1), "Max speed (m/s)": float(tr["speed_ms"].max()),
            "High-intensity movements": hi, "Tracked points": n_pts,
            "Time behind baseline %": float((tr["y"] < 0).mean() * 100) if "y" in tr else np.nan,
            **{f"Zone {k} (m)": v for k, v in zones.items()}}


def squad_movement(tracking: pd.DataFrame, session_id: str, player_ids: list[str], thresholds: dict, hz: float) -> pd.DataFrame:
    rows = []
    for pid in player_ids:
        tr = match_tracking(tracking, session_id, pid)
        s = movement_summary(tr, thresholds, hz)
        if s:
            rows.append({"player_id": pid, **s})
    return pd.DataFrame(rows)


def per_point_peak_speed(tr: pd.DataFrame) -> pd.Series:
    return tr.groupby("point_id", observed=True, sort=False)["speed_ms"].max()


def thirds_peak_speed(tr: pd.DataFrame, point_order: list[str]) -> list[float]:
    """Mean per-point peak movement speed in the first, middle and final third of the match's points."""
    pk = per_point_peak_speed(tr)
    pk.index = pk.index.astype(str)
    v = pk.reindex([str(p) for p in point_order]).to_numpy(float)
    n = v.size
    return [float(np.nanmean(v[k * n // 3:(k + 1) * n // 3])) if n >= 3 else float("nan") for k in range(3)]


def heatmap(tr: pd.DataFrame, bins: tuple[int, int] = (14, 30), extent=(-3.0, COURT_WIDTH + 3.0, -5.0, COURT_LENGTH + 5.0)):
    """Share of time (%) per court cell (x across, y along)."""
    if tr.empty:
        return np.zeros((bins[1], bins[0])), np.linspace(extent[0], extent[1], bins[0] + 1), np.linspace(extent[2], extent[3], bins[1] + 1)
    h, xe, ye = np.histogram2d(tr["x"], tr["y"], bins=bins, range=[[extent[0], extent[1]], [extent[2], extent[3]]])
    h = 100 * h / max(h.sum(), 1)
    return h.T, xe, ye


def zone_table(tr: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    z = zone_distance(tr["speed_ms"].to_numpy(), tr["dist_m"].to_numpy(), thresholds["movement"]["zones"])
    total = sum(z.values()) or 1.0
    return pd.DataFrame({"zone": list(z), "distance_m": list(z.values()), "share_pct": [100 * v / total for v in z.values()]})
