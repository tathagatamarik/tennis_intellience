"""Plain-language coaching points from the match numbers.

Each point says what was seen (with the numbers), what it means, a practice idea, and how sure the app is. Rules are
rules of thumb from coaching practice, not a validated model; they need enough shots or points before they speak,
and every number is an estimate from one camera.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GLOSSARY = {
    "1st serve in %": "Share of first serves that landed in the correct service box.",
    "Double fault": "Both serves of a point missed; the point goes to the receiver.",
    "Ace / unreturned serve": "A serve in that the receiver did not get back.",
    "Not returned": "A ball that landed in and the opponent did not get back (a winner or a forced error; one camera "
                    "cannot tell which).",
    "Error": "A shot into the net, long (past the baseline) or wide (past the sideline).",
    "Deep / short": "Deep: lands within 3 m of the opponent's baseline. Short: lands inside the service line, where "
                    "the opponent can step in and attack.",
    "Cross / line / middle": "Where the shot lands compared with where it was hit from: across the court, along the "
                             "same sideline, or through the middle third.",
    "Speed (km/h)": "Average speed from the racket to the bounce. A radar gun shows the higher speed at the racket.",
    "Contact behind baseline": "How far behind the baseline a player hit rally balls (negative: inside the court).",
    "Recovery": "How far from the middle a player stood when the opponent hit; smaller usually means a better ready "
                "position.",
    "Close call": "A bounce within 15 cm of a line, closer than the app can judge; check it on video.",
}


@dataclass
class Insight:
    player: str
    area: str
    title: str
    saw: str
    means: str
    try_this: str
    confidence: str
    priority: int


def _conf(n: int, hi: int, mid: int) -> str:
    return "high" if n >= hi else ("medium" if n >= mid else "low")


def build(stats: pd.DataFrame, points: pd.DataFrame, shots: pd.DataFrame, quality: dict,
          between_s: float | None = None) -> list[Insight]:
    out: list[Insight] = []
    unclear = float((points["how"] == "unclear").mean() * 100) if len(points) else 0.0
    seen = quality.get("ball_seen_pct", np.nan)
    if len(points) and (unclear > 30 or (np.isfinite(seen) and seen < 50)):
        out.append(Insight("Both", "Data quality", "Many points could not be read fully",
                           f"The ball was seen in {seen:.0f} % of in-play frames and {unclear:.0f} % of points have no "
                           "clear ending.",
                           "Numbers that depend on the ball (in/out, rally length, who won) are less certain in this "
                           "match.",
                           "Film from higher and centred behind the baseline, in good light, at 30 or more frames per "
                           "second; correct point endings in the Points tab.", "high", 0))
    for name, r in stats.iterrows():
        n_srv = int(r.get("points served", 0) or 0)
        fsi = r.get("1st serve in %", np.nan)
        if n_srv >= 8 and np.isfinite(fsi) and fsi < 55:
            out.append(Insight(name, "Serve", "First serves often miss",
                               f"{fsi:.0f} % of first serves went in ({n_srv} service points).",
                               "Many points start on a second serve, which is easier for the opponent to attack.",
                               "Serve 20 first serves at about 80 % pace aiming 1 m inside the lines; count how many go "
                               "in and raise the pace only when 13 or more land.", _conf(n_srv, 20, 8), 1))
        dfs = int(r.get("double faults", 0) or 0)
        if n_srv >= 6 and (dfs >= 3 or dfs / max(n_srv, 1) >= 0.1):
            out.append(Insight(name, "Serve", "Double faults give points away",
                               f"{dfs} double faults in {n_srv} service points.",
                               "Each double fault is a free point for the opponent.",
                               "Build a reliable second serve with more spin and height over the net: 3 sets of 10 "
                               "second serves, aim for 8 of 10 in.", _conf(n_srv, 20, 6), 1))
        s2 = r.get("2nd serve points won %", np.nan)
        if np.isfinite(s2) and s2 < 40 and n_srv >= 8:
            out.append(Insight(name, "Serve", "Second-serve points are hard to win",
                               f"{s2:.0f} % of points won after a second serve.",
                               "The opponent is attacking the second serve.",
                               "Vary second-serve placement (body and backhand side) and practise the first shot after "
                               "the serve.", _conf(n_srv, 20, 8), 2))
        errs, nr = int(r.get("errors", 0) or 0), int(r.get("balls not returned by the opponent", 0) or 0)
        if errs >= 6 and errs > 1.5 * max(nr, 1):
            kinds = {"net": int(r.get("errors: net", 0)), "long": int(r.get("errors: long", 0)), "wide": int(r.get("errors: wide", 0))}
            main = max(kinds, key=kinds.get)
            tip = {"net": "Aim to clear the net by about 1 m on rally balls (a rope or tape above the net helps in practice).",
                   "long": "Add topspin and aim 1-2 m inside the baseline; slow the swing speed slightly on high balls.",
                   "wide": "Aim 1 m inside the sidelines; go for the lines only from a balanced position."}[main]
            out.append(Insight(name, "Rally", f"More errors than balls the opponent could not return ({main} most often)",
                               f"{errs} errors ({kinds['net']} net, {kinds['long']} long, {kinds['wide']} wide) and "
                               f"{nr} balls not returned by the opponent.",
                               "Points are being lost on own errors more than won with pressure.", tip,
                               _conf(errs, 15, 6), 1))
        short, n_r = r.get("short %", np.nan), int(r.get("rally shots seen", 0) or 0)
        if np.isfinite(short) and short >= 40 and n_r >= 10:
            out.append(Insight(name, "Rally", "Many rally balls land short",
                               f"{short:.0f} % of rally balls that landed in bounced inside the service line.",
                               "Short balls let the opponent step in and attack.",
                               "Rally to a target zone between the service line and the baseline; count deep balls "
                               "out of 20.", _conf(n_r, 30, 10), 2))
        dirs = {k: r.get(f"{k} %", np.nan) for k in ("cross", "line", "middle")}
        if n_r >= 10 and all(np.isfinite(v) for v in dirs.values()):
            k, v = max(dirs.items(), key=lambda kv: kv[1])
            if v >= 65:
                out.append(Insight(name, "Tactics", f"Rally direction is predictable ({k})",
                                   f"{v:.0f} % of rally balls went {k if k != 'middle' else 'through the middle'}.",
                                   "An opponent who reads the pattern can move early.",
                                   "Patterns drill: two cross-court balls, then change down the line on a ball that is "
                                   "not too wide.", _conf(n_r, 30, 10), 3))
        tg = {k: r.get(f"serve {k} %", np.nan) for k in ("T", "body", "wide")}
        if n_srv >= 8 and all(np.isfinite(v) for v in tg.values()):
            k, v = max(tg.items(), key=lambda kv: kv[1])
            if v >= 60:
                out.append(Insight(name, "Serve", f"Serve placement is predictable ({k})",
                                   f"{v:.0f} % of serves that went in landed {k if k != 'body' else 'at the body'}.",
                                   "The receiver can guess the serve.",
                                   "Serve in sets of three to T, body and wide; keep the same toss for all three.",
                                   _conf(n_srv, 20, 8), 3))
        behind = r.get("contact behind baseline (m)", np.nan)
        if np.isfinite(behind) and behind >= 2.5 and n_r >= 10:
            out.append(Insight(name, "Movement", "Hitting far behind the baseline",
                               f"Rally balls were hit a median {behind:.1f} m behind the baseline.",
                               "Playing from deep gives the opponent time and angles.",
                               "After a deep ball, recover to about 1 m behind the baseline; practise taking the ball "
                               "on the rise in feeding drills.", _conf(n_r, 30, 10), 2))
        rec = r.get("distance from the middle when the opponent hits (m)", np.nan)
        if np.isfinite(rec) and rec > 1.6 and n_r >= 10:
            out.append(Insight(name, "Movement", "Slow recovery to the middle",
                               f"When the opponent hit, {name} stood a median {rec:.1f} m from the middle of the court.",
                               "Open court is left for the opponent's next shot.",
                               "Recovery drill: after each wide ball, two side-steps back towards the middle before the "
                               "next feed.", _conf(n_r, 30, 10), 2))
        net = int(r.get("shots from the net zone", 0) or 0)
        if net >= 3:
            won_net = _net_points_won(name, points, shots)
            if won_net is not None:
                good = won_net >= 60
                out.append(Insight(name, "Tactics", "Net play works" if good else "Net approaches are not paying off",
                                   f"Won {won_net:.0f} % of points with a shot from the net zone ({net} shots there).",
                                   "Coming forward is winning points." if good else "Approaches are being passed or lobbed.",
                                   "Look for short balls to approach on more often." if good else
                                   "Approach on deeper, straighter balls and split-step before the volley.",
                                   _conf(net, 10, 3), 3))
    if between_s is not None and np.isfinite(between_s) and between_s > 25 and len(points) >= 6:
        out.append(Insight("Both", "Routine", "Long breaks between points",
                           f"The median break between points was {between_s:.0f} s.",
                           "Rules allow 25 s between points (20 s in some events).",
                           "Practise a short between-point routine: turn away, breathe, decide the next serve or return "
                           "plan, start.", _conf(len(points), 20, 6), 4))
    long_r = points[(points["shots"] >= 7) & (points["winner"] != "")] if len(points) else points
    if len(long_r) >= 5:
        w = long_r["winner"].value_counts()
        top, n = w.index[0], int(w.iloc[0])
        if n / len(long_r) >= 0.7:
            out.append(Insight(top, "Rally", "Wins the long rallies",
                               f"Won {n} of {len(long_r)} points with 7 or more shots.",
                               "Consistency is a strength in this match.",
                               "Use it: build points patiently and keep the ball deep before attacking.",
                               _conf(len(long_r), 12, 5), 3))
    return sorted(out, key=lambda i: (i.priority, i.player))


def _net_points_won(name: str, points: pd.DataFrame, shots: pd.DataFrame) -> float | None:
    att = shots[(shots["player"] == name) & shots["at_net"] & (shots["kind"] != "serve")]["attempt"].unique()
    q = points[points["att_last"].isin(att) & (points["winner"] != "")]
    return float(100 * (q["winner"] == name).mean()) if len(q) else None


def to_frame(items: list[Insight]) -> pd.DataFrame:
    return pd.DataFrame([i.__dict__ for i in items])
