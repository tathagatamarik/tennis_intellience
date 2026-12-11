"""Player-role assignment for singles video: the two most persistent person tracks are the players; the one whose
feet are lower in the frame (closer to the camera) is the near player. Everything else (umpire, ball kids, crowd) is
'Other'. Users can relabel tracks manually in the CV Lab.

With a calibrated homography, roles use court y instead (near half: y < net)."""
from __future__ import annotations

import pandas as pd

from core.schema import NET_Y

COLOURS = {"Near player": "#3FB8AF", "Far player": "#CC79A7", "Other": "#8B949E"}


def assign_roles(det: pd.DataFrame, person_class: int = 0, min_share: float = 0.25) -> pd.DataFrame:
    """Returns track_id, n_frames, foot_y (median, pixels), label, colour."""
    p = det[(det["cls"] == person_class) & (det["track_id"] >= 0)]
    if p.empty:
        return pd.DataFrame(columns=["track_id", "n_frames", "foot_y", "label", "colour"])
    n_frames = max(det["frame"].nunique(), 1)
    g = p.groupby("track_id").agg(n_frames=("frame", "nunique"), foot_y=("y2", "median")).reset_index()
    cand = g[g["n_frames"] >= min_share * n_frames].sort_values("n_frames", ascending=False).head(2)
    g["label"] = "Other"
    if len(cand) == 2:
        near = cand.sort_values("foot_y").iloc[-1]["track_id"]
        far = cand.sort_values("foot_y").iloc[0]["track_id"]
        g.loc[g["track_id"] == near, "label"] = "Near player"
        g.loc[g["track_id"] == far, "label"] = "Far player"
    elif len(cand) == 1:
        g.loc[g["track_id"] == cand.iloc[0]["track_id"], "label"] = "Near player"
    g["colour"] = g["label"].map(COLOURS)
    return g.reset_index(drop=True)


def roles_from_court(tracks: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    """Refine near / far using calibrated court y (median per track) for the two player tracks."""
    if "court_y" not in tracks or roles.empty:
        return roles
    r = roles.copy()
    players = r[r["label"].isin(["Near player", "Far player"])]["track_id"]
    med = tracks[tracks["track_id"].isin(players)].groupby("track_id")["court_y"].median()
    for tid, y in med.items():
        r.loc[r["track_id"] == tid, "label"] = "Near player" if y < NET_Y else "Far player"
    r["colour"] = r["label"].map(COLOURS)
    return r
