"""Chart builders shared by pages (Plotly, single dark template)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from visualizations.theme import ACCENT, DIVERGING, GRID, MUTED, SERIES, STATUS, STROKE, WHO, ZONES, style

# Horizontal legend right-aligned just above the plot area; titles stay left-aligned above it.
TOP_LEGEND = dict(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), margin=dict(t=78))


def momentum_chart(mo: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=mo["point"], y=mo["diff"], mode="lines", line=dict(color=ACCENT, width=2), name="Point differential",
                    fill="tozeroy", fillcolor="rgba(63,184,175,0.12)")
    bp = mo[mo["break_point"]]
    fig.add_scatter(x=bp["point"], y=bp["diff"], mode="markers", marker=dict(color="#E69F00", size=7, symbol="diamond"),
                    name="Break point")
    for s, g in mo.groupby("set_no"):
        if s > 1:
            fig.add_vline(x=g["point"].min() - 0.5, line=dict(color=MUTED, dash="dot"), annotation_text=f"Set {s}")
    fig.add_hline(y=0, line=dict(color=GRID))
    fig.update_xaxes(title="Point number")
    fig.update_yaxes(title="Points won minus lost")
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Match momentum (running point differential)", height)


def rally_bars(rb: pd.DataFrame, height: int = 280) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=rb["bucket"], y=rb["won_pct"], marker_color=ACCENT, text=[f"{v:.0f} % of {n}" for v, n in zip(rb["won_pct"], rb["points"])],
                textposition="outside", name="Won %")
    fig.add_hline(y=50, line=dict(color=MUTED, dash="dot"))
    fig.update_yaxes(title="Points won (%)", range=[0, 100])
    fig.update_xaxes(title="Rally length (shots)")
    return style(fig, "Points won by rally length", height)


def end_breakdown_chart(eb: pd.DataFrame, height: int = 320) -> go.Figure:
    g = eb.groupby(["end_by", "end_type"])["points"].sum().reset_index()
    fig = go.Figure()
    for who in ("player", "opponent"):
        d = g[g["end_by"] == who]
        fig.add_bar(y=d["end_type"], x=d["points"], orientation="h", name=f"Ended by {who}", marker_color=WHO[who])
    fig.update_layout(barmode="group", **TOP_LEGEND)
    fig.update_xaxes(title="Points")
    return style(fig, "How points ended", height)


def season_trend_chart(st_df: pd.DataFrame, cols: dict[str, str], height: int = 320) -> go.Figure:
    fig = go.Figure()
    for i, (c, label) in enumerate(cols.items()):
        fig.add_scatter(x=st_df["session_id"], y=st_df[c], mode="lines+markers", name=label, line=dict(color=SERIES[i % len(SERIES)]))
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Across the simulated matches", height)


def radar(scores: dict[str, float], labels: dict[str, str], ref: dict[str, float] | None = None, height: int = 360,
          title: str = "Stroke scorecard (0-100)") -> go.Figure:
    keys = list(labels)
    names = [labels[k].replace(" ", "<br>", 1) if len(labels[k]) > 12 else labels[k] for k in keys]
    theta = names + names[:1]
    r = [scores.get(k, np.nan) for k in keys]
    fig = go.Figure()
    if ref:
        rr = [ref.get(k, np.nan) for k in keys]
        fig.add_scatterpolar(r=rr + rr[:1], theta=theta, name="Squad median", line=dict(color=MUTED, dash="dot"))
    fig.add_scatterpolar(r=r + r[:1], theta=theta, name="Player", fill="toself", line=dict(color=ACCENT),
                         fillcolor="rgba(63,184,175,0.2)")
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor=GRID), angularaxis=dict(gridcolor=GRID),
                                 bgcolor="rgba(0,0,0,0)"), legend=dict(orientation="h", y=-0.1))
    fig = style(fig, title, height)
    fig.update_layout(margin=dict(l=80, r=80, t=50, b=40))
    return fig


def stroke_distribution(st_df: pd.DataFrame, feature: str, label: str, height: int = 320) -> go.Figure:
    fig = go.Figure()
    for s in ("serve", "forehand", "backhand", "volley", "smash"):
        d = st_df.loc[st_df["stroke"] == s, feature].dropna()
        if len(d) >= 5:
            fig.add_violin(y=d, name=s, line_color=STROKE[s], box_visible=True, meanline_visible=True, points=False)
    fig.update_yaxes(title=label)
    fig.update_layout(showlegend=False)
    return style(fig, f"{label} by stroke type", height)


def imu_window_chart(w: pd.DataFrame, height: int = 340) -> go.Figure:
    fig = go.Figure()
    t = w["t_rel"] * 1000
    for c, col, dash in (("gz", "#3FB8AF", None), ("gx", "#56B4E9", None), ("gy", "#999999", "dot")):
        fig.add_scatter(x=t, y=w[c], mode="lines", name=f"{c} (deg/s)", line=dict(color=col, dash=dash))
    fig.add_scatter(x=t, y=w["ax"] * 100, mode="lines", name="ax x100 (g)", line=dict(color="#E69F00", width=1), yaxis="y2")
    fig.add_vline(x=0, line=dict(color="#D55E00", dash="dot"), annotation_text="impact")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="acc x100 (g)"),
                      **TOP_LEGEND)
    fig.update_xaxes(title="Time relative to impact (ms)")
    fig.update_yaxes(title="Angular velocity (deg/s)")
    return style(fig, "Wrist IMU window (200 Hz, simulated)", height)


def score_trend(cards: pd.DataFrame, pid: str, labels: dict[str, str], height: int = 320) -> go.Figure:
    d = cards[cards["player_id"] == pid].sort_values("day_index")
    fig = go.Figure()
    for i, (k, lab) in enumerate(labels.items()):
        if k in d:
            fig.add_scatter(x=d["day_index"], y=d[k].rolling(3, min_periods=1).mean(), mode="lines", name=lab,
                            line=dict(color=SERIES[i % len(SERIES)], width=2))
    fig.update_yaxes(title="Score (3-session rolling mean)", range=[0, 100])
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Scorecard trend", height)


def fatigue_bars(fc: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=fc["stroke"] + " · " + fc["feature"], y=fc["change_pct"],
                marker_color=[("#D55E00" if v < 0 else "#56B4E9") for v in fc["change_pct"].fillna(0)])
    fig.update_yaxes(title="Change, last vs first segment (%)")
    fig.add_hline(y=0, line=dict(color=GRID))
    return style(fig, "Early vs late in the session", height)


def load_chart(lh: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=lh["day_index"], y=lh["serves"], name="Serves", marker_color="#E69F00")
    fig.add_bar(x=lh["day_index"], y=lh["strokes"] - lh["serves"], name="Other strokes", marker_color="#3E6A7A")
    fig.add_scatter(x=lh["day_index"], y=lh["srpe_load"], name="Session-RPE load", yaxis="y2", mode="lines+markers",
                    line=dict(color=ACCENT))
    fig.update_layout(barmode="stack", yaxis2=dict(overlaying="y", side="right", showgrid=False, title="sRPE (AU)"),
                      **TOP_LEGEND)
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_yaxes(title="Strokes")
    return style(fig, "Daily stroke and serve volume (42 days)", height)


def acwr_chart(ac: pd.DataFrame, height: int = 280) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=ac["day_index"], y=ac["ratio_rolling"], name="Rolling 7:28", line=dict(color=ACCENT))
    fig.add_scatter(x=ac["day_index"], y=ac["ewma_ratio"], name="EWMA 7:28", line=dict(color="#E69F00", dash="dot"))
    fig.add_hline(y=1.0, line=dict(color=GRID))
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_yaxes(title="Acute : chronic ratio")
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Workload change descriptor (sRPE)", height)


def zscore_heatmap(z: pd.DataFrame, height: int = 360) -> go.Figure:
    pv = z.pivot(index="player_id", columns="label", values="dz")
    fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, colorscale=DIVERGING, zmid=0, zmin=-3, zmax=3,
                               text=np.round(pv.values, 1), texttemplate="%{text}",
                               colorbar=dict(title="dir. z", thickness=10),
                               hovertemplate="%{y} · %{x}<br>directional z %{z:.2f}<extra></extra>"))
    fig.update_xaxes(tickangle=-30)
    return style(fig, "Deviation from each player's own baseline (directional z)", height)


def status_bar(status: pd.DataFrame, height: int = 220) -> go.Figure:
    c = status["status"].value_counts()
    fig = go.Figure()
    for s, col in STATUS.items():
        fig.add_bar(y=["Squad"], x=[int(c.get(s, 0))], name=s, orientation="h", marker_color=col)
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.3), xaxis=dict(title="Players", dtick=1))
    return style(fig, "Monitoring status", height)


def zone_bars(zt: pd.DataFrame, height: int = 260) -> go.Figure:
    fig = go.Figure(go.Bar(x=zt["zone"], y=zt["distance_m"], marker_color=[ZONES.get(z, ACCENT) for z in zt["zone"]],
                           text=[f"{v:.0f} %" for v in zt["share_pct"]], textposition="outside"))
    fig.update_yaxes(title="Distance (m)")
    return style(fig, "Court-movement distance by speed zone", height)


def placement_bars(sp: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for i, side in enumerate(("deuce", "ad")):
        d = sp[sp["serve_side"] == side]
        fig.add_bar(x=d["serve_target"], y=d["share_pct"], name=f"{side} share %", marker_color=SERIES[i],
                    text=[f"{w:.0f} % won" for w in d["won_pct"]], textposition="outside")
    fig.update_yaxes(title="Share of first serves in (%)", range=[0, 100])
    fig.update_layout(barmode="group", **TOP_LEGEND)
    return style(fig, "First-serve placement and points won", height)


def direction_bars(sd: pd.DataFrame, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for i, s in enumerate(("forehand", "backhand")):
        d = sd[sd["stroke"] == s]
        fig.add_bar(x=d["direction"], y=d["share_pct"], name=s, marker_color=STROKE[s])
    fig.update_yaxes(title="Share of groundstrokes (%)")
    fig.update_layout(barmode="group", **TOP_LEGEND)
    return style(fig, "Groundstroke direction", height)


def fusion_chart(res: dict, height: int = 380) -> go.Figure:
    fig = go.Figure()
    for key, name, col, mode in (("truth", "Simulated truth", "#D6DCE4", "lines"), ("wear", "Wearable", "#56B4E9", "markers"),
                                 ("video_aligned", "Video (aligned)", "#CC79A7", "markers"), ("fused", "Fused", "#E69F00", "lines")):
        xy = res[key]
        fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode=mode, name=name, line=dict(color=col, width=2),
                        marker=dict(color=col, size=3, opacity=0.5))
    fig.update_xaxes(title="x across court (m)")
    fig.update_yaxes(title="y along court (m)", scaleanchor="x", scaleratio=1)
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Baseline-rally drill: positions", height)


def fusion_error_chart(res: dict, height: int = 380) -> go.Figure:
    fig = go.Figure()
    t = res["grid"]
    for key, name, col in (("wear", "Wearable", "#56B4E9"), ("video_aligned", "Video (aligned)", "#CC79A7"),
                           ("fused", "Fused", "#E69F00")):
        e = np.hypot(*(res[key] - res["truth"]).T)
        fig.add_scatter(x=t, y=pd.Series(e).rolling(10, min_periods=1).mean(), mode="lines", name=name, line=dict(color=col))
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Position error, 1 s rolling mean (m)")
    fig.update_layout(**TOP_LEGEND)
    return style(fig, "Error against simulated truth", height)
