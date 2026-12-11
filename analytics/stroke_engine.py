"""Stroke biomechanics from wrist / trunk IMU features: session aggregates, scorecards, fatigue comparison.

Single wrist IMU + trunk IMU support racket-speed proxies, wrist and forearm angular velocities, impact shock,
swing timing and trunk-to-wrist sequencing. They do not support joint torques, elbow or shoulder loading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.helpers import cv, piecewise_score

SCORE_NOTE = "Simulated indicator, not a clinically validated measurement."
SENSOR_NOTE = ("Wrist IMU (dominant forearm) and trunk IMU (upper back). Racket speed is a wrist-sensor estimate; "
               "no joint torques, elbow or shoulder loads are derived.")


def session_aggregates(strokes: pd.DataFrame, ideal_lag: float) -> pd.DataFrame:
    """One row per player and session with the features every scorecard and monitoring variable uses."""
    rows = []
    for (pid, sid), g in strokes.groupby(["player_id", "session_id"], observed=True, sort=True):
        if g.empty:
            continue
        sv = g[g["stroke"] == "serve"]
        fh, bh = g[g["stroke"] == "forehand"], g[g["stroke"] == "backhand"]
        gs = g[g["stroke"].isin(["forehand", "backhand"])]
        rows.append({
            "player_id": str(pid), "session_id": str(sid), "n_strokes": len(g), "n_serves": len(sv),
            "serve_racket_mean": float(sv["racket_speed_kmh"].mean()) if len(sv) >= 5 else np.nan,
            "serve_racket_cv": cv(sv["racket_speed_kmh"]) if len(sv) >= 10 else np.nan,
            "serve_knee_drive_cv": cv(sv["knee_drive_g"]) if len(sv) >= 10 else np.nan,
            "serve_lag_cv": cv(sv["sequencing_lag_ms"]) if len(sv) >= 10 else np.nan,
            "serve_lag_offset_ms": float(abs(sv["sequencing_lag_ms"].mean() - ideal_lag)) if len(sv) >= 10 else np.nan,
            "fh_racket_mean": float(fh["racket_speed_kmh"].mean()) if len(fh) else np.nan,
            "bh_racket_mean": float(bh["racket_speed_kmh"].mean()) if len(bh) else np.nan,
            "fh_sweet_spot": float(fh["sweet_spot_proxy"].mean()) if len(fh) >= 10 else np.nan,
            "bh_sweet_spot": float(bh["sweet_spot_proxy"].mean()) if len(bh) >= 10 else np.nan,
            "fh_shock_cv": cv(fh["impact_shock_g"]) if len(fh) >= 10 else np.nan,
            "bh_shock_cv": cv(bh["impact_shock_g"]) if len(bh) >= 10 else np.nan,
            "groundstroke_shock_cv": cv(gs["impact_shock_g"]) if len(gs) >= 10 else np.nan,
            "groundstroke_swing_cv": cv(gs["swing_time_ms"]) if len(gs) >= 10 else np.nan,
            "trunk_rot_mean": float(g["trunk_rot_dps"].mean()),
            "provenance": "algorithmic_estimate"})
    return pd.DataFrame(rows)


def score_session(row: pd.Series | dict, scoring: dict) -> dict[str, float]:
    sc = scoring["scorecards"]
    out = {}
    for dim, spec in sc.items():
        if not isinstance(spec, dict) or "features" not in spec:
            continue
        vals = [piecewise_score(row.get(f, np.nan), b["good"], b["poor"]) for f, b in spec["features"].items()]
        vals = [v for v in vals if np.isfinite(v)]
        out[dim] = float(np.mean(vals)) if vals else np.nan
    return out


def dimensions(scoring: dict) -> dict[str, str]:
    return {k: v["label"] for k, v in scoring["scorecards"].items() if isinstance(v, dict) and "features" in v}


def scorecards(strokes: pd.DataFrame, sessions: pd.DataFrame, scoring: dict) -> pd.DataFrame:
    """Per player and session: the five dimension scores (0-100) plus day index."""
    agg = session_aggregates(strokes, scoring["scorecards"]["ideal_serve_lag_ms"])
    if agg.empty:
        return agg
    sc = agg.apply(lambda r: pd.Series(score_session(r, scoring)), axis=1)
    out = pd.concat([agg[["player_id", "session_id"]], sc], axis=1)
    return out.merge(sessions[["session_id", "day_index", "type", "label"]].astype({"session_id": str}), on="session_id")


def window_scores(cards: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    d = cards[(cards["day_index"] >= lo) & (cards["day_index"] <= hi)]
    return d.groupby("player_id")[[c for c in cards.columns if c not in ("player_id", "session_id", "day_index", "type", "label")]].mean()


def breakdown(agg_row: pd.Series, scoring: dict) -> pd.DataFrame:
    """Feature-level detail behind each dimension score."""
    rows = []
    for dim, spec in scoring["scorecards"].items():
        if not isinstance(spec, dict) or "features" not in spec:
            continue
        for f, b in spec["features"].items():
            v = agg_row.get(f, np.nan)
            rows.append({"dimension": spec["label"], "feature": f, "value": v, "good": b["good"], "poor": b["poor"],
                         "feature_score": piecewise_score(v, b["good"], b["poor"])})
    return pd.DataFrame(rows)


def stroke_mix(strokes: pd.DataFrame) -> pd.DataFrame:
    return strokes.groupby(["player_id", "stroke"], observed=True).size().rename("count").reset_index()


def fatigue_comparison(st: pd.DataFrame) -> pd.DataFrame:
    """First vs last set (match) or first vs last third (training) of one session, per stroke type: feature means."""
    if st.empty:
        return pd.DataFrame()
    if st["set_no"].max() > 1:
        a, b = st[st["set_no"] == st["set_no"].min()], st[st["set_no"] == st["set_no"].max()]
        la, lb = f"Set {int(st['set_no'].min())}", f"Set {int(st['set_no'].max())}"
    else:
        q = st["t"].quantile([1 / 3, 2 / 3]).to_numpy()
        a, b = st[st["t"] <= q[0]], st[st["t"] >= q[1]]
        la, lb = "First third", "Final third"
    rows = []
    for stroke in ("serve", "forehand", "backhand"):
        for feat in ("racket_speed_kmh", "sweet_spot_proxy", "sequencing_lag_ms", "impact_shock_g"):
            xa = a.loc[a["stroke"] == stroke, feat].dropna()
            xb = b.loc[b["stroke"] == stroke, feat].dropna()
            if len(xa) < 5 or len(xb) < 5:
                continue
            rows.append({"stroke": stroke, "feature": feat, la: xa.mean(), lb: xb.mean(), "change": xb.mean() - xa.mean(),
                         "change_pct": 100 * (xb.mean() - xa.mean()) / abs(xa.mean()) if xa.mean() else np.nan})
    return pd.DataFrame(rows)
