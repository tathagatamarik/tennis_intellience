"""Thermal (surface temperature) analytics: session regions, dominant-side differences against each player's own
baseline, trends and observations. Research indicator only."""
from __future__ import annotations

import numpy as np
import pandas as pd

THERMAL_CAPTION = ("Simulated surface-temperature research indicator. Skin temperature cannot establish injury, "
                   "inflammation or tissue temperature. In tennis the dominant arm and shoulder normally respond more "
                   "than the other side, so differences are compared with each player's own baseline.")


def session_regions(thermal: pd.DataFrame, player_id: str, session_id: str) -> pd.DataFrame:
    t = thermal[(thermal["player_id"].astype(str) == player_id) & (thermal["session_id"].astype(str) == session_id)]
    return t.reset_index(drop=True)


def side_table(t: pd.DataFrame) -> pd.DataFrame:
    """Region x side pivot for one session: post temperatures, deltas and the dominant-minus-non-dominant difference."""
    if t.empty:
        return pd.DataFrame()
    pv = t.pivot_table(index="region", columns="side", values=["post_c", "delta_c"], aggfunc="first")
    out = pd.DataFrame({"post_dom_c": pv[("post_c", "dominant")], "post_nondom_c": pv[("post_c", "non_dominant")],
                        "delta_dom_c": pv[("delta_c", "dominant")], "delta_nondom_c": pv[("delta_c", "non_dominant")]})
    out["side_diff_c"] = out["post_dom_c"] - out["post_nondom_c"]
    return out.reset_index()


def baseline_diff(thermal: pd.DataFrame, player_id: str, lo: int = -34, hi: int = -7) -> pd.DataFrame:
    """Per region: the player's baseline mean and SD of the dominant-side difference."""
    t = thermal[(thermal["player_id"].astype(str) == player_id) & (thermal["side"] == "dominant")
                & (thermal["day_index"] >= lo) & (thermal["day_index"] <= hi)]
    g = t.groupby("region")["side_diff_c"]
    return pd.DataFrame({"baseline_mean_c": g.mean(), "baseline_sd_c": g.std(ddof=1)}).reset_index()


def compare_to_baseline(t_session: pd.DataFrame, thermal: pd.DataFrame, player_id: str, obs_threshold_c: float = 0.4) -> pd.DataFrame:
    st = side_table(t_session)
    if st.empty:
        return st
    bl = baseline_diff(thermal, player_id)
    out = st.merge(bl, on="region", how="left")
    out["above_baseline_c"] = out["side_diff_c"] - out["baseline_mean_c"]
    out["observation"] = np.where(out["above_baseline_c"] >= obs_threshold_c, "observation for review", "")
    return out


def trend(thermal: pd.DataFrame, player_id: str, region: str = "shoulder") -> pd.DataFrame:
    t = thermal[(thermal["player_id"].astype(str) == player_id) & (thermal["region"] == region) & (thermal["side"] == "dominant")]
    return t.sort_values("day_index")[["day_index", "session_id", "post_c", "delta_c", "side_diff_c"]]


def observations(cmp: pd.DataFrame) -> list[str]:
    out = []
    for r in cmp[cmp["observation"] != ""].itertuples():
        out.append(f"{r.region.replace('_', ' ').title()}: dominant-side difference {r.side_diff_c:+.2f} degC, "
                   f"{r.above_baseline_c:+.2f} degC above this player's own baseline. Observation for review by "
                   "qualified staff; it does not indicate injury or inflammation.")
    return out
