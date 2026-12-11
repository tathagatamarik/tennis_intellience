"""Load and fatigue monitoring: individual-baseline deviation flags (rule-based).

Outputs monitoring classes and explanations only. There is no probability output and no machine-learning
injury model; see docs/METHODOLOGY.md section 5.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from analytics.stroke_engine import session_aggregates
from core.schema import MonitoringStatus

STATUS_ORDER = [MonitoringStatus.NORMAL.value, MonitoringStatus.ATTENTION.value, MonitoringStatus.REVIEW.value]
BASE_LO, BASE_HI = -34, -7


@dataclass
class FlagExplanation:
    variable: str
    label: str
    current_value: float
    baseline_mean: float
    baseline_sd: float
    z: float
    rule_triggered: str
    plain_language_text: str


def daily_table(load_history: pd.DataFrame, strokes: pd.DataFrame, thermal: pd.DataFrame, sessions: pd.DataFrame,
                ideal_lag: float) -> pd.DataFrame:
    """One row per player and day with every monitored raw value (NaN where no session that day)."""
    lh = load_history[["player_id", "day_index", "session_id", "serves", "strokes", "srpe_load", "high_intensity_moves",
                       "max_speed_ms", "label"]].copy()
    lh["player_id"] = lh["player_id"].astype(str)
    lh["session_id"] = lh["session_id"].astype(str)
    agg = session_aggregates(strokes, ideal_lag)
    if not agg.empty:
        lh = lh.merge(agg[["player_id", "session_id", "serve_racket_mean", "serve_lag_cv", "groundstroke_shock_cv"]],
                      on=["player_id", "session_id"], how="left")
    th = thermal[(thermal["side"] == "dominant") & (thermal["region"] == "shoulder")][["player_id", "session_id", "side_diff_c"]]
    th = th.rename(columns={"side_diff_c": "shoulder"}).astype({"player_id": str, "session_id": str})
    lh = lh.merge(th, on=["player_id", "session_id"], how="left")
    return lh.sort_values(["player_id", "day_index"]).reset_index(drop=True)


def deviation(dp: pd.DataFrame, column: str, source: str, direction: str, sd_floor_cv: float, acute: int = 7) -> dict:
    """z of the current window (days -6..0) against the player's own prior 28 days (days -34..-7).

    Load variables: current 7-day sum (load) or 7-day maximum (load_max) vs the distribution of 7-day rolling
    sums / maxima in the baseline window.
    Session-level variables: mean of current-window sessions vs the distribution of baseline session values.
    z = (current - mean) / max(sd, sd_floor_cv * |mean|).
    """
    s = dp.set_index("day_index")[column].astype(float)
    if source in ("load", "load_max"):
        roll = (s.fillna(0.0).rolling(acute, min_periods=acute).sum() if source == "load"
                else s.replace(0.0, np.nan).rolling(acute, min_periods=1).max())
        cur = float(roll.get(0, np.nan))
        base = roll.loc[(roll.index >= BASE_LO) & (roll.index <= BASE_HI)].dropna()
    else:
        cur_vals = s.loc[(s.index > -acute) & (s.index <= 0)].dropna()
        cur = float(cur_vals.mean()) if len(cur_vals) else np.nan
        base = s.loc[(s.index >= BASE_LO) & (s.index <= BASE_HI)].dropna()
    if base.size < 5 or not np.isfinite(cur):
        return {"current": cur, "mean": np.nan, "sd": np.nan, "z": np.nan, "dz": np.nan}
    m = float(base.mean())
    sd_eff = max(float(base.std(ddof=1)), sd_floor_cv * abs(m), 1e-9)
    z = (cur - m) / sd_eff
    dz = z if direction == "up" else (-z if direction == "down" else abs(z))
    return {"current": cur, "mean": m, "sd": sd_eff, "z": float(z), "dz": float(dz)}


def monotonic_trend(dp: pd.DataFrame, column: str, direction: str, n: int, min_change_sd: float, baseline_sd: float) -> bool:
    s = dp[["day_index", column]].dropna().sort_values("day_index")[column].to_numpy(float)
    if s.size < n or not np.isfinite(baseline_sd) or baseline_sd <= 0:
        return False
    last = s[-n:]
    d = np.diff(last)
    up = bool(np.all(d > 0)) and (last[-1] - last[0]) >= min_change_sd * baseline_sd
    down = bool(np.all(d < 0)) and (last[0] - last[-1]) >= min_change_sd * baseline_sd
    return up if direction == "up" else (down if direction == "down" else (up or down))


def classify(dz: dict[str, float], trends: list[str], rules: dict) -> tuple[str, list[str]]:
    """Review: any dz >= review_z, or >= review_min_variables variables with dz >= attention_z.
    Attention: one variable with dz >= attention_z, or a qualifying monotonic trend. Normal otherwise."""
    att, rev = rules["attention_z"], rules["review_z"]
    valid = {k: v for k, v in dz.items() if v is not None and np.isfinite(v)}
    at_att = [k for k, v in valid.items() if v >= att]
    at_rev = [k for k, v in valid.items() if v >= rev]
    trig = [f"{k}: z >= {rev}" for k in at_rev]
    if len(at_att) >= rules.get("review_min_variables", 2):
        trig.append(f"{len(at_att)} variables with z >= {att}")
    if trig:
        return MonitoringStatus.REVIEW.value, trig
    if at_att:
        return MonitoringStatus.ATTENTION.value, [f"{k}: z >= {att}" for k in at_att]
    if trends:
        return MonitoringStatus.ATTENTION.value, [f"{k}: monotonic trend over {rules['trend_sessions']} sessions" for k in trends]
    return MonitoringStatus.NORMAL.value, []


def _text(label: str, cur: float, m: float, z: float, rule: str) -> str:
    where = "above" if z > 0 else "below"
    return (f"{label} is {cur:,.2f}, {abs(z):.1f} baseline SD {where} this player's own 28-day baseline ({m:,.2f}). "
            f"Rule: {rule}. This is a monitoring observation for coaching and sports-science review, not a medical finding.")


def monitoring_board(daily: pd.DataFrame, players: pd.DataFrame, scoring: dict):
    """Returns (status table, {player_id: [explanations]}, long z-score table)."""
    rules = scoring["monitoring"]
    variables = rules["variables"]
    status_rows, flags, zrows = [], {}, []
    for pid in players["player_id"].astype(str):
        dp = daily[daily["player_id"] == pid]
        if dp.empty:
            continue
        dz, devs, trends = {}, {}, []
        for var, c in variables.items():
            dv = deviation(dp, c["column"], c["source"], c["direction"], c.get("sd_floor_cv", rules["sd_floor_cv"]),
                           rules["acute_days"])
            devs[var], dz[var] = dv, dv["dz"]
            zrows.append({"player_id": pid, "variable": var, "label": c["label"], "z": dv["z"], "dz": dv["dz"],
                          "current": dv["current"], "baseline_mean": dv["mean"], "baseline_sd": dv["sd"],
                          "direction": c["direction"], "source": c["source"]})
            if c["source"] not in ("load", "load_max"):
                base = dp[(dp["day_index"] >= BASE_LO) & (dp["day_index"] <= BASE_HI)][c["column"]].dropna()
                bsd = float(base.std(ddof=1)) if base.size > 2 else np.nan
                if monotonic_trend(dp, c["column"], c["direction"], rules["trend_sessions"], rules["trend_min_sd"], bsd):
                    trends.append(var)
        status, trig = classify(dz, trends, rules)
        expl = []
        for var, c in variables.items():
            dv = devs[var]
            hit = np.isfinite(dv["dz"]) and dv["dz"] >= rules["attention_z"]
            if hit or var in trends:
                rule = (f"z >= {rules['review_z']}" if hit and dv["dz"] >= rules["review_z"] else
                        f"z >= {rules['attention_z']}" if hit else f"monotonic trend over {rules['trend_sessions']} sessions")
                expl.append(asdict(FlagExplanation(var, c["label"], dv["current"], dv["mean"], dv["sd"], dv["z"], rule,
                                                   _text(c["label"], dv["current"], dv["mean"], dv["z"], rule))))
        flags[pid] = expl
        top = max((v for v in dz.values() if np.isfinite(v)), default=np.nan)
        status_rows.append({"player_id": pid, "status": status, "n_flags": len(expl), "max_directional_z": top,
                            "rules": "; ".join(trig), "provenance": "algorithmic_estimate"})
    st = pd.DataFrame(status_rows)
    if not st.empty:
        st = st.merge(players[["player_id", "name", "style"]].astype({"player_id": str}), on="player_id")
        st["status_rank"] = st["status"].map({s: i for i, s in enumerate(STATUS_ORDER)})
    return st, flags, pd.DataFrame(zrows)


def acute_chronic(load_history: pd.DataFrame, player_id: str, column: str = "srpe_load") -> pd.DataFrame:
    """7-day and 28-day rolling sums, EWMA (spans 7 / 28) and their ratio - a workload-change descriptor only."""
    d = load_history[load_history["player_id"].astype(str) == player_id].sort_values("day_index")
    s = d.set_index("day_index")[column].astype(float).fillna(0.0)
    out = pd.DataFrame({"day_index": s.index, "daily": s.values})
    out["acute_7d"] = s.rolling(7, min_periods=7).sum().values
    out["chronic_28d"] = s.rolling(28, min_periods=28).sum().values
    out["ratio_rolling"] = out["acute_7d"] / (out["chronic_28d"] / 4)
    ea = s.ewm(span=7, adjust=False).mean()
    ec = s.ewm(span=28, adjust=False).mean()
    out["ewma_ratio"] = (ea / ec).values
    return out
