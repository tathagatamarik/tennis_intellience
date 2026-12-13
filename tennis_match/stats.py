"""Match numbers per player from shots, points and player tracks.

Speeds are average speeds from the racket to the bounce (distance / time), which are lower than the peak speed a
radar gun shows at the racket. Distances and positions come from the players' feet on the court.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import CENTER_X, COURT_LENGTH as L, NEAR_SERVICE_Y, NET_Y, SERVICE_LINE_OFFSET

THIRD = 8.23 / 6                   # a third of the singles court width, measured from the centre


def depth_zone(land_y: float, hitter_side: str) -> str:
    d = (L - land_y) if hitter_side == "near" else land_y          # distance from the receiver's baseline
    if d <= 3.0:
        return "deep"
    return "mid" if d <= L / 2 - SERVICE_LINE_OFFSET else "short"


def direction(hit_x: float, land_x: float) -> str:
    if abs(land_x - CENTER_X) < THIRD:
        return "middle"
    if abs(hit_x - CENTER_X) <= 0.7:
        return "cross"
    return "line" if np.sign(hit_x - CENTER_X) == np.sign(land_x - CENTER_X) else "cross"


def serve_target(land_x: float) -> str:
    off = abs(land_x - CENTER_X)
    return "T" if off < THIRD else ("body" if off < 2 * THIRD else "wide")


def enrich(shots: pd.DataFrame, points: pd.DataFrame, ids: dict, names: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add player names and shot descriptors (depth, direction, serve target, speed)."""
    s = shots.copy()
    s["player"] = [names.get(ids.get((a, side), "A" if side == "near" else "B"), side)
                   for a, side in zip(s["attempt"], s["side"])]
    landed = s["land_t"].notna()
    s["depth"] = [depth_zone(y, sd) if ok else "" for y, sd, ok in zip(s["land_y"], s["side"], landed)]
    s["direction"] = [direction(hx, lx) if ok and np.isfinite(hx) else "" for hx, lx, ok in zip(s["hit_x"], s["land_x"], landed)]
    s["target"] = [serve_target(lx) if ok and k == "serve" else "" for lx, k, ok in zip(s["land_x"], s["kind"], landed)]
    ok = landed & ~s["inferred"] & s["hit_x"].notna()
    dist = np.hypot(s["land_x"] - s["hit_x"], s["land_y"] - s["hit_y"])
    dt = s["land_t"] - s["t"]
    s["speed_kmh"] = np.where(ok & (dt > 0.15), dist / dt.where(dt > 0.15) * 3.6, np.nan)
    s.loc[(s["speed_kmh"] < 20) | (s["speed_kmh"] > 260), "speed_kmh"] = np.nan
    s["in_play"] = s["call"].isin(["in", "close"])
    s["at_net"] = (s["hit_y"] - NET_Y).abs() < SERVICE_LINE_OFFSET
    s["behind_m"] = np.where(s["side"] == "near", -s["hit_y"], s["hit_y"] - L)
    p = points.copy()

    def who(att, side):
        if not isinstance(side, str) or side not in ("near", "far"):
            return ""
        return names.get(ids.get((att, side), "A" if side == "near" else "B"), side)
    p["server"] = [who(a, sd) for a, sd in zip(p["att_last"], p["server_side"])]
    p["winner"] = [who(a, sd) for a, sd in zip(p["att_last"], p["winner_side"])]
    p["receiver"] = [who(a, "far" if sd == "near" else "near") for a, sd in zip(p["att_last"], p["server_side"])]
    return s, p


def _pct(a, b):
    return float(100 * a / b) if b else np.nan


def player_stats(s: pd.DataFrame, p: pd.DataFrame, tracks: pd.DataFrame, ids: dict, names: dict, fps: float) -> pd.DataFrame:
    """One row per player."""
    rows = []
    for pid, name in names.items():
        sv = p[p["server"] == name]
        rv = p[p["receiver"] == name]
        my = s[s["player"] == name]
        serves1 = len(sv)
        first_in = int(sv["first_in"].sum())
        second = sv[~sv["first_in"]]
        second_in = int((second["second_in"] == True).sum())  # noqa: E712
        dfs = int(sv["double_fault"].sum())
        decided = p[p["winner"] != ""]
        won = int((decided["winner"] == name).sum())
        rally = my[(my["kind"] != "serve")]
        r_land = rally[rally["call"] != ""]
        errs = rally[rally["call"] == "out"]
        last = s.sort_values("t").groupby("attempt").tail(1)
        not_ret = last[(last["player"] == name) & last["in_play"] & (last["kind"] != "serve")]
        aces = sv[sv["how"] == "ace or unreturned serve"]
        returns = my[my["kind"] == "return"]
        in_rally = r_land[r_land["in_play"]]
        deep = in_rally["depth"].value_counts(normalize=True)
        dirs = in_rally["direction"].value_counts(normalize=True)
        s_in = my[(my["kind"] == "serve") & my["in_play"]]
        tgt = s_in["target"].value_counts(normalize=True)
        sv1 = sv[sv["first_in"]]
        sv2 = second[second["second_in"] == True]  # noqa: E712
        rows.append({
            "player": name,
            "points won": won, "points decided": len(decided),
            "points served": serves1,
            "1st serve in %": _pct(first_in, serves1),
            "2nd serve in %": _pct(second_in, len(second)),
            "double faults": dfs,
            "aces / unreturned serves": len(aces),
            "1st serve points won %": _pct(int((sv1["winner"] == name).sum()), int((sv1["winner"] != "").sum())),
            "2nd serve points won %": _pct(int((sv2["winner"] == name).sum()), int((sv2["winner"] != "").sum())),
            "return points won %": _pct(int((rv["winner"] == name).sum()), int((rv["winner"] != "").sum())),
            "returns in %": _pct(int(returns["in_play"].sum()), int((returns["call"] != "").sum())),
            "rally shots seen": len(rally),
            "rally shots in %": _pct(int(r_land["in_play"].sum()), len(r_land)),
            "errors": len(errs),
            "errors: net": int((errs["err"] == "net").sum()),
            "errors: long": int(errs["err"].str.contains("long").sum()),
            "errors: wide": int((errs["err"] == "wide").sum()),
            "balls not returned by the opponent": len(not_ret),
            "deep %": float(100 * deep.get("deep", 0)) if len(in_rally) else np.nan,
            "short %": float(100 * deep.get("short", 0)) if len(in_rally) else np.nan,
            "cross %": float(100 * dirs.get("cross", 0)) if len(in_rally) else np.nan,
            "line %": float(100 * dirs.get("line", 0)) if len(in_rally) else np.nan,
            "middle %": float(100 * dirs.get("middle", 0)) if len(in_rally) else np.nan,
            "serve T %": float(100 * tgt.get("T", 0)) if len(s_in) else np.nan,
            "serve body %": float(100 * tgt.get("body", 0)) if len(s_in) else np.nan,
            "serve wide %": float(100 * tgt.get("wide", 0)) if len(s_in) else np.nan,
            "1st serve speed (km/h)": float(my[(my["kind"] == "serve")]["speed_kmh"].median()) if my["speed_kmh"].notna().any() else np.nan,
            "rally shot speed (km/h)": float(rally["speed_kmh"].median()) if rally["speed_kmh"].notna().any() else np.nan,
            "contact behind baseline (m)": float(rally[~rally["at_net"] & ~rally["inferred"]]["behind_m"].median()) if len(rally) else np.nan,
            "shots from the net zone": int(rally["at_net"].sum()),
        })
    out = pd.DataFrame(rows).set_index("player")
    mv = movement(tracks, p, s, ids, names, fps)
    return out.join(mv)


def movement(tracks: pd.DataFrame, p: pd.DataFrame, s: pd.DataFrame, ids: dict, names: dict, fps: float) -> pd.DataFrame:
    """Distance per point, top speed (guide), time near the net, recovery to the middle when the opponent hits."""
    res = {n: {"distance (m)": 0.0, "pts": 0, "top": [], "net_frames": 0, "frames": 0, "recovery": []} for n in names.values()}
    if tracks is None or tracks.empty:
        return pd.DataFrame(index=list(names.values()))
    for r in p.itertuples():
        for side in ("near", "far"):
            name = names.get(ids.get((r.att_last, side), "A" if side == "near" else "B"))
            if name is None:
                continue
            g = tracks[(tracks["side"] == side) & (tracks["t"] >= r.t0) & (tracks["t"] <= r.t1)]
            if len(g) < 3:
                continue
            xy = g[["x", "y"]].to_numpy()
            step = np.hypot(*np.diff(xy, axis=0).T)
            dt = np.diff(g["t"].to_numpy())
            v = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
            ok = v < 9.0
            res[name]["distance (m)"] += float(step[ok].sum())
            res[name]["pts"] += 1
            if ok.any():
                res[name]["top"].append(float(pd.Series(v[ok]).rolling(5, min_periods=3).mean().max()))
            res[name]["net_frames"] += int(((g["y"] - NET_Y).abs() < SERVICE_LINE_OFFSET).sum())
            res[name]["frames"] += len(g)
    from tennis_match.players import at
    for r in s.itertuples():
        opp = "far" if r.side == "near" else "near"
        name = names.get(ids.get((r.attempt, opp), "A" if opp == "near" else "B"))
        q = at(tracks, opp, r.t)
        if name is not None and q is not None and r.kind != "serve" and abs(q[1] - NET_Y) > SERVICE_LINE_OFFSET:
            res[name]["recovery"].append(abs(q[0] - CENTER_X))
    rows = []
    for n, d in res.items():
        rows.append({"player": n, "distance (m)": d["distance (m)"],
                     "distance per point (m)": d["distance (m)"] / d["pts"] if d["pts"] else np.nan,
                     "top speed (m/s, guide)": max(d["top"]) if d["top"] else np.nan,
                     "time near the net %": _pct(d["net_frames"], d["frames"]),
                     "distance from the middle when the opponent hits (m)": float(np.median(d["recovery"])) if d["recovery"] else np.nan})
    return pd.DataFrame(rows).set_index("player")


def rally_lengths(p: pd.DataFrame) -> pd.DataFrame:
    """Points won by rally length (shots in the final rally, serve included)."""
    q = p[p["winner"] != ""].copy()
    q["length"] = pd.cut(q["shots"], [0, 3, 6, 9, 100], labels=["1-3", "4-6", "7-9", "10+"])
    return q.groupby(["length", "winner"], observed=False).size().unstack(fill_value=0)


def between_points(p: pd.DataFrame) -> float:
    """Median time from the end of one point to the first serve of the next (s)."""
    if len(p) < 2:
        return np.nan
    gaps = p["t0"].to_numpy()[1:] - p["t1"].to_numpy()[:-1]
    gaps = gaps[(gaps > 0) & (gaps < 120)]
    return float(np.median(gaps)) if len(gaps) else np.nan
