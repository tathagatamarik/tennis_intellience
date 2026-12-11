"""Tactical analytics: serve placement, return depth, shot direction, serve +1 patterns, backhand under extended
rallies, opponent targeting, pressure points and rule-based insights."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import CENTER_X
from utils.helpers import pct


def serve_placement(p: pd.DataFrame, who: str = "player", first_only: bool = True) -> pd.DataFrame:
    sv = p[(p["server"] == who) & (p["end_type"] != "double_fault")]
    if first_only:
        sv = sv[sv["first_serve_in"]]
    if sv.empty:
        return pd.DataFrame(columns=["serve_side", "serve_target", "serves", "share_pct", "won_pct", "avg_kmh"])
    g = sv.groupby(["serve_side", "serve_target"])
    out = pd.DataFrame({"serves": g.size(), "won": g["winner"].apply(lambda s: int((s == who).sum())),
                        "avg_kmh": g["serve_speed_kmh"].mean()}).reset_index()
    out["share_pct"] = 100 * out["serves"] / out.groupby("serve_side")["serves"].transform("sum")
    out["won_pct"] = 100 * out["won"] / out["serves"]
    return out


def serve_landings(shots: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    s = shots[(shots["stroke"] == "serve") & (shots["hitter"] == who)]
    return s[["shot_id", "point_id", "land_x", "land_y", "speed_kmh", "direction", "result"]]


def return_depth(shots: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    r = shots[(shots["is_return"]) & (shots["hitter"] == who)]
    if r.empty:
        return pd.DataFrame(columns=["outcome", "returns", "share_pct"])
    oc = np.where(r["result"].astype(str).str.startswith("error"), "error", r["depth"].astype(str))
    g = pd.Series(oc).value_counts()
    return pd.DataFrame({"outcome": g.index, "returns": g.values, "share_pct": 100 * g.values / g.sum()})


def shot_direction(shots: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    s = shots[(shots["hitter"] == who) & (shots["stroke"].isin(["forehand", "backhand"]))]
    if s.empty:
        return pd.DataFrame()
    g = s.groupby(["stroke", "direction"], observed=True)
    out = pd.DataFrame({"shots": g.size(), "avg_kmh": g["speed_kmh"].mean(),
                        "winners": g["result"].apply(lambda x: int((x == "winner").sum())),
                        "errors": g["result"].apply(lambda x: int(x.astype(str).str.startswith("error").sum()))}).reset_index()
    out["stroke"] = out["stroke"].astype(str)
    out["direction"] = out["direction"].astype(str)
    out["share_pct"] = 100 * out["shots"] / out.groupby("stroke")["shots"].transform("sum")
    return out


def serve_plus_one(p: pd.DataFrame, shots: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    """Server's first shot after the return (the '+1'), by stroke: share and points won."""
    sv_pts = p[(p["server"] == who) & (p["rally_length"] >= 3)]["point_id"]
    s = shots[shots["point_id"].isin(sv_pts) & (shots["result"] != "fault")].sort_values(["point_id", "shot_no"])
    third = s.groupby("point_id", observed=True).nth(2)
    third = third[third["hitter"] == who]
    if third.empty:
        return pd.DataFrame()
    w = p.set_index("point_id")["winner"]
    third = third.assign(won=third["point_id"].map(w) == who)
    g = third.groupby("stroke", observed=True)
    out = pd.DataFrame({"shots": g.size(), "won_pct": 100 * g["won"].mean()}).reset_index()
    out["share_pct"] = 100 * out["shots"] / out["shots"].sum()
    return out


def backhand_under_rally(p: pd.DataFrame, shots: pd.DataFrame, long_min: int, who: str = "player") -> dict:
    """Backhand unforced-error rate (per backhand) in extended rallies (shot number >= long_min) vs earlier shots."""
    ue_pts = p[(p["end_type"] == "unforced_error") & (p["end_by"] == who) & (p["end_stroke"] == "backhand")]["point_id"]
    bh = shots[(shots["hitter"] == who) & (shots["stroke"] == "backhand")]
    last = shots.groupby("point_id", observed=True)["shot_no"].transform("max")
    is_last = shots["shot_no"] == last
    bh_ue = shots[is_last & shots["point_id"].isin(ue_pts) & (shots["stroke"] == "backhand") & (shots["hitter"] == who)]
    long_bh = bh[bh["shot_no"] >= long_min]
    short_bh = bh[bh["shot_no"] < long_min]
    n_long_ue = int((bh_ue["shot_no"] >= long_min).sum())
    n_short_ue = int((bh_ue["shot_no"] < long_min).sum())
    return {"bh_long": len(long_bh), "bh_short": len(short_bh), "ue_long": n_long_ue, "ue_short": n_short_ue,
            "rate_long": n_long_ue / len(long_bh) if len(long_bh) else np.nan,
            "rate_short": n_short_ue / len(short_bh) if len(short_bh) else np.nan}


def opponent_targeting(shots: pd.DataFrame, hand: str) -> dict:
    """Share of opponent groundstrokes landing on the squad player's backhand half (stored frame: player at y=0;
    a right-hander's forehand side is +x)."""
    o = shots[(shots["hitter"] == "opponent") & (shots["stroke"].isin(["forehand", "backhand"])) & (shots["result"].isin(["in", "winner"]))]
    if o.empty:
        return {"to_backhand_pct": np.nan, "n": 0}
    bh_side = o["land_x"] < CENTER_X if hand == "R" else o["land_x"] > CENTER_X
    return {"to_backhand_pct": float(100 * bh_side.mean()), "n": int(len(o))}


def pressure_table(p: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    rows = []
    for name, m in (("Pressure points", p["pressure"]), ("Other points", ~p["pressure"]), ("Break points (serving)", p["break_point"] & (p["server"] == who)),
                    ("Break points (returning)", p["break_point"] & (p["server"] != who)), ("Tiebreak points", p["is_tiebreak"])):
        g = p[m]
        rows.append({"situation": name, "points": len(g), "won_pct": pct((g["winner"] == who).sum(), len(g))})
    return pd.DataFrame(rows)


def insights(p: pd.DataFrame, shots: pd.DataFrame, hand: str, thresholds: dict) -> list[str]:
    out = []
    sp = serve_placement(p)
    T = thresholds["serve"]
    for side, g in sp.groupby("serve_side"):
        if g["serves"].sum() >= T["min_serves_per_side"]:
            top = g.sort_values("share_pct").iloc[-1]
            if top["share_pct"] > 100 * T["predictable_share"]:
                out.append(f"Serve pattern: {top['share_pct']:.0f} % of first serves on the {side} side went {top['serve_target']} "
                           f"({top['won_pct']:.0f} % won). A predictable pattern can be read by returners.")
    if not sp.empty:
        best = sp[sp["serves"] >= 6].sort_values("won_pct")
        if not best.empty:
            b = best.iloc[-1]
            out.append(f"Most effective first serve: {b['serve_side']} side {b['serve_target']} ({b['won_pct']:.0f} % won from {int(b['serves'])}).")
    tg = opponent_targeting(shots, hand)
    if tg["n"] >= 30 and tg["to_backhand_pct"] > 58:
        out.append(f"Opponent directed {tg['to_backhand_pct']:.0f} % of groundstrokes to the backhand side.")
    rb = p.assign(long=p["rally_length"] >= 9)
    lw, sw = pct((rb[rb["long"]]["winner"] == "player").sum(), int(rb["long"].sum())), pct((rb[~rb["long"]]["winner"] == "player").sum(), int((~rb["long"]).sum()))
    if np.isfinite(lw) and rb["long"].sum() >= 10:
        out.append(f"Rallies of 9+ shots: {lw:.0f} % won vs {sw:.0f} % in shorter points.")
    pt = pressure_table(p)
    pr, ot = pt.iloc[0]["won_pct"], pt.iloc[1]["won_pct"]
    if np.isfinite(pr) and np.isfinite(ot) and abs(pr - ot) >= 6:
        out.append(f"Pressure points won {pr:.0f} % vs {ot:.0f} % on other points.")
    return out
