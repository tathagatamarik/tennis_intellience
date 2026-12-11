"""To-scale tennis court (ITF dimensions) drawn with Plotly shapes. Vertical orientation: the squad player's baseline
is at the bottom (y = 0), the opponent's at the top (y = 23.77). x runs across the court (0 .. 10.97 doubles)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.schema import CENTER_X, COURT_LENGTH as L, COURT_WIDTH as W, FAR_SERVICE_Y, NEAR_SERVICE_Y, NET_Y, SINGLES_X0, SINGLES_X1
from visualizations.theme import COURT_FILL, COURT_LINE, COURT_SURROUND, SEQUENTIAL, style

MARGIN_X, MARGIN_Y = 3.5, 5.5


def court_figure(height: int = 620, title: str | None = None, half: str | None = None) -> go.Figure:
    """half: None (full court), 'far' (opponent half only) or 'near' (player half only)."""
    fig = go.Figure()
    line = dict(color=COURT_LINE, width=1.6)
    shapes = [
        dict(type="rect", x0=-MARGIN_X, y0=-MARGIN_Y, x1=W + MARGIN_X, y1=L + MARGIN_Y, line=dict(width=0),
             fillcolor=COURT_SURROUND, layer="below"),
        dict(type="rect", x0=0, y0=0, x1=W, y1=L, line=line, fillcolor=COURT_FILL, layer="below"),
        dict(type="line", x0=SINGLES_X0, y0=0, x1=SINGLES_X0, y1=L, line=line, layer="below"),
        dict(type="line", x0=SINGLES_X1, y0=0, x1=SINGLES_X1, y1=L, line=line, layer="below"),
        dict(type="line", x0=SINGLES_X0, y0=NEAR_SERVICE_Y, x1=SINGLES_X1, y1=NEAR_SERVICE_Y, line=line, layer="below"),
        dict(type="line", x0=SINGLES_X0, y0=FAR_SERVICE_Y, x1=SINGLES_X1, y1=FAR_SERVICE_Y, line=line, layer="below"),
        dict(type="line", x0=CENTER_X, y0=NEAR_SERVICE_Y, x1=CENTER_X, y1=FAR_SERVICE_Y, line=line, layer="below"),
        dict(type="line", x0=CENTER_X, y0=0, x1=CENTER_X, y1=0.15, line=line, layer="below"),
        dict(type="line", x0=CENTER_X, y0=L, x1=CENTER_X, y1=L - 0.15, line=line, layer="below"),
        dict(type="line", x0=-0.9, y0=NET_Y, x1=W + 0.9, y1=NET_Y, line=dict(color="#E6EDF3", width=3), layer="below"),
    ]
    fig.update_layout(shapes=shapes)
    y0, y1 = -MARGIN_Y, L + MARGIN_Y
    if half == "far":
        y0 = NET_Y - 1
    elif half == "near":
        y1 = NET_Y + 1
    fig.update_xaxes(range=[-MARGIN_X, W + MARGIN_X], showgrid=False, zeroline=False, visible=False, constrain="domain")
    fig.update_yaxes(range=[y0, y1], showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1)
    style(fig, title, height)
    fig.update_layout(margin=dict(l=10, r=10, t=40 if title else 10, b=10), showlegend=True,
                      legend=dict(orientation="h", y=-0.02))
    return fig


def add_heatmap(fig: go.Figure, h: np.ndarray, xe: np.ndarray, ye: np.ndarray, name: str = "Time share (%)") -> go.Figure:
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    z = np.where(h > 0, h, np.nan)
    fig.add_heatmap(x=xc, y=yc, z=z, colorscale=SEQUENTIAL, opacity=0.8, zsmooth="best", showscale=True,
                    colorbar=dict(title="%", thickness=10), hovertemplate="x %{x:.1f} m, y %{y:.1f} m<br>%{z:.2f} %<extra></extra>",
                    name=name)
    return fig


def add_points(fig: go.Figure, df: pd.DataFrame, x: str, y: str, color: str, name: str, size: int = 7,
               hover: str | None = None, opacity: float = 0.8, symbol: str = "circle") -> go.Figure:
    fig.add_scatter(x=df[x], y=df[y], mode="markers", name=name, opacity=opacity,
                    marker=dict(size=size, color=color, symbol=symbol, line=dict(color="#0E1117", width=0.5)),
                    text=df[hover] if hover and hover in df else None,
                    hovertemplate=("%{text}<br>" if hover else "") + "x %{x:.2f} m, y %{y:.2f} m<extra>" + name + "</extra>")
    return fig
