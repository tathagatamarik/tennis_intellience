"""Charts for the Match Video Lab (court drawn to scale; near baseline at the bottom)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.schema import COURT_LENGTH as L, COURT_WIDTH as W
from visualizations.court import add_heatmap, add_points, court_figure
from visualizations.theme import SERIES, style

CALL_COL = {"in": "#3FB8AF", "close": "#F0E442", "out": "#D55E00"}


def landings(shots: pd.DataFrame, player: str, kind: str = "rally", height: int = 520) -> go.Figure:
    """Where a player's shots bounced (serves or rally balls), coloured by the call."""
    s = shots[(shots["player"] == player) & shots["land_t"].notna()]
    s = s[s["kind"] == "serve"] if kind == "serve" else s[s["kind"] != "serve"]
    fig = court_figure(height, f"{player}: {'serves' if kind == 'serve' else 'rally balls'}, where they bounced")
    for c, col in CALL_COL.items():
        g = s[s["call"] == c].assign(label=lambda d: d["kind"] + " " + d["depth"] + " " + d["direction"])
        if len(g):
            add_points(fig, g, "land_x", "land_y", col, c, size=8, hover="label")
    return fig


def positions(tracks: pd.DataFrame, shots: pd.DataFrame, player: str, ids: dict, names: dict, height: int = 520) -> go.Figure:
    """Where a player stood during play (heat map) and where they hit from (dots)."""
    rev = {v: k for k, v in names.items()}
    pid = rev.get(player)
    keys = [(a, side) for (a, side), who in ids.items() if who == pid]
    fig = court_figure(height, f"{player}: court position and contact points")
    if tracks is not None and len(tracks) and keys:
        from tennis_match.points import windows  # noqa: F401  (attempt windows are encoded in ids)
        mask = np.zeros(len(tracks), bool)
        att = tracks.get("attempt")
        if att is not None:
            for a, side in keys:
                mask |= (att == a).to_numpy() & (tracks["side"] == side).to_numpy()
        g = tracks[mask]
        if len(g):
            h, xe, ye = np.histogram2d(g["x"], g["y"], bins=[np.linspace(-3.5, W + 3.5, 30), np.linspace(-5.5, L + 5.5, 50)])
            add_heatmap(fig, 100 * h.T / max(h.sum(), 1), xe, ye)
    hs = shots[(shots["player"] == player) & ~shots["inferred"]]
    if len(hs):
        add_points(fig, hs.assign(label=hs["kind"]), "hit_x", "hit_y", "#E6EDF3", "contact", size=6, hover="label")
    return fig


def rally_length_bars(rl: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(rl.columns):
        fig.add_bar(x=[str(x) for x in rl.index], y=rl[c], name=str(c), marker_color=SERIES[i % len(SERIES)])
    fig.update_layout(barmode="group", xaxis_title="shots in the rally", yaxis_title="points won")
    return style(fig, "Points won by rally length", height)


def share_bars(stats: pd.DataFrame, cols: list[str], title: str, height: int = 280) -> go.Figure:
    fig = go.Figure()
    for i, (name, r) in enumerate(stats.iterrows()):
        fig.add_bar(x=[c.replace(" %", "") for c in cols], y=[r.get(c, np.nan) for c in cols], name=name,
                    marker_color=SERIES[i % len(SERIES)])
    fig.update_layout(barmode="group", yaxis_title="%")
    return style(fig, title, height)


def speed_box(shots: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for i, (name, g) in enumerate(shots[shots["speed_kmh"].notna()].groupby("player")):
        for kind in ("serve", "rally"):
            q = g[g["kind"] == "serve"] if kind == "serve" else g[g["kind"] != "serve"]
            if len(q):
                fig.add_box(y=q["speed_kmh"], name=f"{name} {kind}", marker_color=SERIES[i % len(SERIES)], boxpoints="all")
    fig.update_layout(yaxis_title="km/h (racket to bounce)", showlegend=False)
    return style(fig, "Ball speed, average from racket to bounce", height)
