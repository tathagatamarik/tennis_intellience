"""Thermal charts: schematic body map (dominant vs non-dominant side), side comparison and trend."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from visualizations.charts import TOP_LEGEND
from visualizations.theme import DIVERGING, MUTED, PANEL, style

# Abstract 0..100 frame. Front view centred at x=22.5, back view at x=77.5. The dominant side is always drawn on the
# viewer's left in both views so dominant and non-dominant columns line up (schematic, not anatomical mirroring).
REGION_POS = {
    "front": {"shoulder": (11, 85), "elbow": (15, 72), "forearm": (16, 64), "quadriceps": (6, 50), "knee": (6, 38)},
    "back": {"lower_back": (5, 66), "calf": (6, 28)},
}
VIEW_CX = {"front": 22.5, "back": 77.5}


def _silhouette(cx: float) -> list[dict]:
    line = dict(color="#3A4452", width=1.5)
    fill = PANEL
    return [
        dict(type="circle", x0=cx - 5, y0=89, x1=cx + 5, y1=99, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 10, y0=58, x1=cx + 10, y1=88, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 18, y0=58, x1=cx - 12, y1=86, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx + 12, y0=58, x1=cx + 18, y1=86, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 9.5, y0=20, x1=cx - 1.5, y1=58, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx + 1.5, y0=20, x1=cx + 9.5, y1=58, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 9, y0=13, x1=cx - 2.5, y1=20, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx + 2.5, y0=13, x1=cx + 9, y1=20, line=line, fillcolor=fill, layer="below"),
    ]


def body_map(regions: pd.DataFrame, value: str = "delta_c", height: int = 480, title: str | None = None) -> go.Figure:
    """regions: rows (region, side, value) with side in {dominant, non_dominant}."""
    fig = go.Figure()
    shapes = _silhouette(VIEW_CX["front"]) + _silhouette(VIEW_CX["back"])
    xs, ys, vals, labels = [], [], [], []
    for view, regs in REGION_POS.items():
        for reg, (dx, y) in regs.items():
            for side, sgn in (("dominant", -1), ("non_dominant", 1)):
                r = regions[(regions["region"] == reg) & (regions["side"] == side)]
                if r.empty:
                    continue
                xs.append(VIEW_CX[view] + sgn * dx)
                ys.append(y)
                vals.append(float(r[value].iloc[0]))
                labels.append(f"{reg.replace('_', ' ')} · {side.replace('_', '-')} ({view})")
    v = np.array(vals)
    mid = float(np.median(v)) if v.size else 0.0
    span = float(max(np.abs(v - mid).max(), 0.3)) if v.size else 1.0
    fig.add_scatter(x=xs, y=ys, mode="markers", showlegend=False, text=labels,
                    marker=dict(size=24, color=v, colorscale=DIVERGING, cmin=mid - span, cmax=mid + span,
                                line=dict(color="#0E1117", width=1), colorbar=dict(title="degC", thickness=10)),
                    hovertemplate="%{text}<br>%{marker.color:.2f} degC<extra></extra>")
    for view, cx in VIEW_CX.items():
        fig.add_annotation(x=cx, y=5, text=f"{view.capitalize()} view", showarrow=False, font=dict(color=MUTED, size=11))
        fig.add_annotation(x=cx - 14, y=103, text="Dominant", showarrow=False, font=dict(color=MUTED, size=10))
        fig.add_annotation(x=cx + 14, y=103, text="Non-dominant", showarrow=False, font=dict(color=MUTED, size=10))
    fig.update_layout(shapes=shapes)
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(visible=False, range=[0, 107], scaleanchor="x", scaleratio=1)
    return style(fig, title or "Schematic body-region map (simulated)", height)


def side_bars(cmp: pd.DataFrame, height: int = 330) -> go.Figure:
    fig = go.Figure()
    lab = cmp["region"].str.replace("_", " ")
    fig.add_bar(x=lab, y=cmp["post_dom_c"], name="Dominant (post)", marker_color="#E69F00")
    fig.add_bar(x=lab, y=cmp["post_nondom_c"], name="Non-dominant (post)", marker_color="#56B4E9")
    for r, l in zip(cmp.itertuples(), lab):
        if getattr(r, "observation", ""):
            fig.add_annotation(x=l, y=max(r.post_dom_c, r.post_nondom_c) + 0.2, text=f"{r.above_baseline_c:+.2f} vs baseline",
                               showarrow=False, font=dict(color="#D55E00", size=10))
    lo = float(np.nanmin(cmp[["post_dom_c", "post_nondom_c"]].values)) - 1
    fig.update_yaxes(title="Post-session surface temperature (degC)", range=[lo, lo + 5])
    fig.update_layout(barmode="group", **TOP_LEGEND)
    return style(fig, "Dominant vs non-dominant by region", height)


def shoulder_trend(tr: pd.DataFrame, base_mean: float, base_sd: float, height: int = 300) -> go.Figure:
    fig = go.Figure()
    if np.isfinite(base_mean):
        fig.add_hrect(y0=base_mean - base_sd, y1=base_mean + base_sd, fillcolor="rgba(86,180,233,0.10)", line_width=0,
                      annotation_text="own baseline +/- 1 SD", annotation_position="top left")
    fig.add_scatter(x=tr["day_index"], y=tr["side_diff_c"], mode="lines+markers", name="Dominant minus non-dominant",
                    line=dict(color="#E69F00", width=2))
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_yaxes(title="degC")
    return style(fig, "Shoulder side difference after sessions", height)
