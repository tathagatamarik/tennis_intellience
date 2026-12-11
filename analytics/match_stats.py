"""Match statistics from point-by-point data: serve, return, pressure points, errors and rally length.

Every function takes the points (and shots) of one match unless stated otherwise. 'who' is "player" (squad
player) or "opponent".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.helpers import pct

OTHER = {"player": "opponent", "opponent": "player"}


def match_points(points: pd.DataFrame, session_id: str, player_id: str) -> pd.DataFrame:
    p = points[(points["session_id"].astype(str) == session_id) & (points["player_id"].astype(str) == player_id)]
    return p.sort_values("t_start").reset_index(drop=True)


def match_shots(shots: pd.DataFrame, session_id: str, player_id: str) -> pd.DataFrame:
    return shots[(shots["session_id"].astype(str) == session_id) & (shots["player_id"].astype(str) == player_id)]


def serve_return(p: pd.DataFrame, who: str) -> dict:
    sv = p[p["server"] == who]
    rt = p[p["server"] == OTHER[who]]
    first = sv[sv["first_serve_in"]]
    second = sv[(~sv["first_serve_in"]) & (sv["end_type"] != "double_fault")]
    second_all = sv[~sv["first_serve_in"]]
    bp_faced = sv[sv["break_point"]]
    bp_opp = rt[rt["break_point"]]
    return {
        "Points won": int((p["winner"] == who).sum()),
        "Aces": int(((p["end_type"] == "ace") & (p["end_by"] == who)).sum()),
        "Double faults": int(((p["end_type"] == "double_fault") & (p["end_by"] == who)).sum()),
        "1st serve in %": pct(len(first), len(sv)),
        "1st serve points won %": pct((first["winner"] == who).sum(), len(first)),
        "2nd serve points won %": pct((second_all["winner"] == who).sum(), len(second_all)),
        "Avg 1st serve km/h": float(first["serve_speed_kmh"].mean()) if len(first) else np.nan,
        "Max serve km/h": float(sv.loc[sv["end_type"] != "double_fault", "serve_speed_kmh"].max()) if len(sv) else np.nan,
        "Avg 2nd serve km/h": float(second["serve_speed_kmh"].mean()) if len(second) else np.nan,
        "Service points won %": pct((sv["winner"] == who).sum(), len(sv)),
        "Return points won %": pct((rt["winner"] == who).sum(), len(rt)),
        "Break points saved": f"{int((bp_faced['winner'] == who).sum())}/{len(bp_faced)}",
        "Break points converted": f"{int((bp_opp['winner'] == who).sum())}/{len(bp_opp)}",
        "Winners": int(((p["end_type"] == "winner") & (p["end_by"] == who)).sum()),
        "Unforced errors": int(((p["end_type"] == "unforced_error") & (p["end_by"] == who)).sum()),
        "Forced errors": int(((p["end_type"] == "forced_error") & (p["end_by"] == who)).sum()),
        "Pressure points won %": pct((p[p["pressure"]]["winner"] == who).sum(), int(p["pressure"].sum())),
    }


def stat_table(p: pd.DataFrame) -> pd.DataFrame:
    a, b = serve_return(p, "player"), serve_return(p, "opponent")
    return pd.DataFrame({"Statistic": list(a), "Player": list(a.values()), "Opponent": list(b.values())})


def rally_buckets(p: pd.DataFrame, short_max: int, medium_max: int) -> pd.DataFrame:
    """Points won by rally-length bucket (rally length counts shots in play, serve included)."""
    lab = np.where(p["rally_length"] <= short_max, f"0-{short_max}",
                   np.where(p["rally_length"] <= medium_max, f"{short_max + 1}-{medium_max}", f"{medium_max + 1}+"))
    g = p.assign(bucket=lab).groupby("bucket")
    out = pd.DataFrame({"points": g.size(), "won": g["winner"].apply(lambda s: int((s == "player").sum()))})
    out["won_pct"] = 100 * out["won"] / out["points"]
    order = [f"0-{short_max}", f"{short_max + 1}-{medium_max}", f"{medium_max + 1}+"]
    return out.reindex([o for o in order if o in out.index]).reset_index()


def momentum(p: pd.DataFrame) -> pd.DataFrame:
    """Running point differential (player - opponent) and set / game markers."""
    d = np.where(p["winner"] == "player", 1, -1).cumsum()
    return pd.DataFrame({"point": np.arange(1, len(p) + 1), "diff": d, "set_no": p["set_no"].to_numpy(),
                         "t_min": p["t_start"].to_numpy() / 60.0, "server": p["server"].to_numpy(),
                         "pressure": p["pressure"].to_numpy(), "break_point": p["break_point"].to_numpy()})


def end_breakdown(p: pd.DataFrame) -> pd.DataFrame:
    """How points ended, by who ended them and with which stroke."""
    g = p.groupby(["end_by", "end_type", "end_stroke"]).size().rename("points").reset_index()
    return g.sort_values("points", ascending=False)


def set_split(p: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    rows = []
    for s, g in p.groupby("set_no"):
        d = serve_return(g, who)
        rows.append({"set_no": int(s), "1st serve in %": d["1st serve in %"], "Avg 1st serve km/h": d["Avg 1st serve km/h"],
                     "Winners": d["Winners"], "Unforced errors": d["Unforced errors"], "Points won %": pct(d["Points won"], len(g))})
    return pd.DataFrame(rows)


def thirds(p: pd.DataFrame, who: str = "player") -> pd.DataFrame:
    """First, middle and final third of the match's points (fatigue-related change, descriptive only)."""
    n = len(p)
    rows = []
    for k, name in enumerate(("First third", "Middle third", "Final third")):
        g = p.iloc[k * n // 3:(k + 1) * n // 3]
        d = serve_return(g, who)
        rally_shots = g["rally_length"].sum()
        rows.append({"segment": name, "points": len(g), "1st serve in %": d["1st serve in %"],
                     "Avg 1st serve km/h": d["Avg 1st serve km/h"], "Unforced errors": d["Unforced errors"],
                     "UE per 100 rally shots": 100 * d["Unforced errors"] / rally_shots if rally_shots else np.nan,
                     "Points won %": pct(d["Points won"], len(g))})
    return pd.DataFrame(rows)


def squad_match_table(matches: pd.DataFrame, points: pd.DataFrame, session_id: str) -> pd.DataFrame:
    rows = []
    m = matches[matches["session_id"].astype(str) == session_id]
    for r in m.itertuples():
        p = match_points(points, session_id, str(r.player_id))
        d = serve_return(p, "player")
        rows.append({"player_id": str(r.player_id), "opponent_id": r.opponent_id, "result": "W" if r.won else "L",
                     "score": r.score, "duration_min": r.duration_min, "points": len(p),
                     "points_won_pct": pct(d["Points won"], len(p)), "first_in_pct": d["1st serve in %"],
                     "first_won_pct": d["1st serve points won %"], "second_won_pct": d["2nd serve points won %"],
                     "aces": d["Aces"], "double_faults": d["Double faults"], "winners": d["Winners"],
                     "unforced_errors": d["Unforced errors"], "avg_first_serve_kmh": d["Avg 1st serve km/h"],
                     "return_won_pct": d["Return points won %"], "bp_saved": d["Break points saved"],
                     "bp_converted": d["Break points converted"], "avg_rally": float(p["rally_length"].mean())})
    return pd.DataFrame(rows)


def season_trend(matches: pd.DataFrame, points: pd.DataFrame, player_id: str) -> pd.DataFrame:
    """Per-match key statistics across all simulated matches for one player."""
    rows = []
    for r in matches[matches["player_id"].astype(str) == player_id].itertuples():
        p = match_points(points, str(r.session_id), player_id)
        d = serve_return(p, "player")
        rows.append({"session_id": str(r.session_id), "surface": r.surface, "result": "W" if r.won else "L",
                     "score": r.score, "first_in_pct": d["1st serve in %"], "first_won_pct": d["1st serve points won %"],
                     "second_won_pct": d["2nd serve points won %"], "aces": d["Aces"], "double_faults": d["Double faults"],
                     "winners": d["Winners"], "unforced_errors": d["Unforced errors"],
                     "avg_first_serve_kmh": d["Avg 1st serve km/h"], "points_won_pct": pct(d["Points won"], len(p))})
    return pd.DataFrame(rows).sort_values("session_id").reset_index(drop=True)
