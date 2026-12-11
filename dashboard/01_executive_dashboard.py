"""Executive Dashboard: squad results for the selected match day, key serve / error indicators, load trend, flags."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from core import state
from dashboard.common import fmt
from visualizations import charts
from visualizations.theme import ACCENT, STATUS, style

COMPARE = {"first_in_pct": "1st serve in %", "first_won_pct": "1st serve points won %", "second_won_pct": "2nd serve points won %",
           "return_won_pct": "Return points won %", "winners": "Winners", "unforced_errors": "Unforced errors",
           "avg_first_serve_kmh": "Avg 1st serve km/h", "avg_rally": "Average rally length"}


def body(b, f):
    sm = state.squad_matches()
    status, _, _ = state.monitoring()
    mv = state.movement()
    recs = state.recommendations()
    day = b.sessions[b.sessions["session_id"] == b.match_session_id].iloc[0]
    st.subheader(f"Match day {b.match_session_id} | {day['date']} | {len(sm)} squad matches")

    c = st.columns(5)
    c[0].metric("Matches won", f"{int((sm['result'] == 'W').sum())} / {len(sm)}")
    c[1].metric("Squad 1st serve in", fmt(sm["first_in_pct"].mean(), 1, " %"))
    c[2].metric("Squad 2nd serve won", fmt(sm["second_won_pct"].mean(), 1, " %"))
    c[3].metric("Winners / unforced errors", f"{int(sm['winners'].sum())} / {int(sm['unforced_errors'].sum())}")
    c[4].metric("Average match time", f"{sm['duration_min'].mean():.0f} min")
    c = st.columns(5)
    c[0].metric("Aces / double faults", f"{int(sm['aces'].sum())} / {int(sm['double_faults'].sum())}")
    c[1].metric("Return points won", fmt(sm["return_won_pct"].mean(), 1, " %"))
    c[2].metric("Court distance (mean)", fmt(mv["Distance (m)"].mean() if len(mv) else float("nan"), 0, " m"))
    n_rev = int((status["status"] == "Sports-science review recommended").sum())
    n_att = int((status["status"] == "Attention required").sum())
    c[3].metric("Flags: review / attention", f"{n_rev} / {n_att}")
    c[4].metric("Open recommendations", f"{len(recs)}")
    state.provenance("simulated", "algorithmic_estimate",
                     note="Point-by-point simulated matches; movement from 10 Hz simulated court tracking.")

    st.markdown("#### Results")
    tbl = sm.assign(player=sm["player_id"].map(b.player_label))[["player", "opponent_id", "result", "score", "duration_min",
                                                                   "points_won_pct", "first_in_pct", "aces", "double_faults",
                                                                   "winners", "unforced_errors", "bp_saved", "bp_converted"]]
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "points_won_pct": st.column_config.NumberColumn("points won %", format="%.1f"),
        "first_in_pct": st.column_config.NumberColumn("1st in %", format="%.1f"),
        "duration_min": st.column_config.NumberColumn("minutes", format="%.0f")})

    left, right = st.columns([3, 2])
    with left:
        key = st.selectbox("Compare players by", list(COMPARE), format_func=COMPARE.get, key="exec_metric")
        d = sm.sort_values(key)
        fig = go.Figure(go.Bar(x=d[key], y=d["player_id"].map(b.player_label), orientation="h", marker_color=ACCENT,
                               text=[fmt(v, 1) for v in d[key]], textposition="outside"))
        st.plotly_chart(style(fig, COMPARE[key], 360), width="stretch")
    with right:
        st.plotly_chart(charts.status_bar(status), width="stretch")
        st.caption("Status classes: " + " | ".join(f"<span style='color:{v}'>{k}</span>" for k, v in STATUS.items()),
                   unsafe_allow_html=True)

    st.markdown("#### Squad load trend (42 days)")
    lh = b.load_history[b.load_history["label"] != "off"]
    trend = lh.groupby(["day_index", "label"], observed=True)[["strokes", "serves", "srpe_load"]].mean().reset_index()
    fig = go.Figure()
    fig.add_bar(x=trend["day_index"], y=trend["serves"], name="Serves (mean)", marker_color="#E69F00")
    fig.add_bar(x=trend["day_index"], y=trend["strokes"] - trend["serves"], name="Other strokes (mean)", marker_color="#3E6A7A")
    fig.add_scatter(x=trend["day_index"], y=trend["srpe_load"], name="sRPE load (mean)", yaxis="y2", line=dict(color=ACCENT))
    fig.update_layout(barmode="stack", yaxis2=dict(overlaying="y", side="right", showgrid=False, title="AU"),
                      **charts.TOP_LEGEND)
    fig.update_xaxes(title="Day (0 = selected match day)")
    st.plotly_chart(style(fig, None, 320), width="stretch")
    state.provenance("simulated", note="Daily stroke counts come from the simulated wrist IMU stroke detector.")

    st.markdown("#### Monitoring flags")
    t = status.sort_values(["status_rank", "max_directional_z"], ascending=[False, False])
    st.dataframe(t[["player_id", "name", "style", "status", "n_flags", "max_directional_z", "rules"]], hide_index=True,
                 width="stretch", column_config={"max_directional_z": st.column_config.NumberColumn("max z", format="%.2f")})
    state.provenance("algorithmic_estimate", note="Individual-baseline deviation rules (config/scoring.yaml). "
                     "Not a medical assessment.")


state.page("Executive Dashboard", body, "Squad overview for the selected match day")
