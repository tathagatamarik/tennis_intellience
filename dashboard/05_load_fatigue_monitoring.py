"""Load & Fatigue Monitoring: individual-baseline deviation flags, z-score board, load history and workload ratio."""
from __future__ import annotations

import streamlit as st

from analytics import monitoring as mon
from core import state
from dashboard.common import DISCLAIMER, explanation_card, status_badge
from visualizations import charts


def body(b, f):
    st.warning(DISCLAIMER)
    status, flags, z = state.monitoring()
    S = state.scoring()["monitoring"]

    left, right = st.columns([2, 3])
    with left:
        st.plotly_chart(charts.status_bar(status), width="stretch")
        t = status.sort_values(["status_rank", "max_directional_z"], ascending=[False, False])
        st.dataframe(t[["player_id", "name", "status", "n_flags", "max_directional_z"]], hide_index=True, width="stretch",
                     column_config={"max_directional_z": st.column_config.NumberColumn("max z", format="%.2f")})
    with right:
        st.plotly_chart(charts.zscore_heatmap(z), width="stretch")
    st.caption(f"Current window: last {S['acute_days']} days. Baseline: each player's own prior 28 days. Attention at "
               f"directional z >= {S['attention_z']}, review at >= {S['review_z']} or {S['review_min_variables']} variables at "
               f"attention, or a monotonic trend over {S['trend_sessions']} sessions. SD floors prevent tiny baselines "
               "inflating z.")
    state.provenance("algorithmic_estimate")

    st.markdown(f"#### {b.player_label(f.player_id)}")
    row = status[status["player_id"] == f.player_id]
    if len(row):
        st.markdown(status_badge(row["status"].iloc[0]) + (f" &nbsp; {row['rules'].iloc[0]}" if row["rules"].iloc[0] else ""),
                    unsafe_allow_html=True)
    ex = flags.get(f.player_id, [])
    if ex:
        for e in ex:
            explanation_card(e)
    else:
        st.caption("No variable outside this player's usual range.")
    pz = z[z["player_id"] == f.player_id][["label", "current", "baseline_mean", "baseline_sd", "z", "direction"]]
    st.dataframe(pz.round(3), hide_index=True, width="stretch")

    lh = b.load_history[b.load_history["player_id"] == f.player_id].sort_values("day_index")
    st.plotly_chart(charts.load_chart(lh), width="stretch")
    a, bcol = st.columns(2)
    with a:
        st.plotly_chart(charts.acwr_chart(mon.acute_chronic(b.load_history, f.player_id)), width="stretch")
        st.caption("Acute:chronic ratios are shown as a description of workload change only. They are not used as a "
                   "predictor of anything.")
    with bcol:
        d = state.daily()
        d = d[(d["player_id"] == f.player_id)][["day_index", "label", "serves", "strokes", "srpe_load", "high_intensity_moves",
                                                 "max_speed_ms", "serve_racket_mean", "serve_lag_cv", "shoulder"]]
        st.dataframe(d.sort_values("day_index", ascending=False).round(3), hide_index=True, width="stretch", height=330)
    state.provenance("simulated", "algorithmic_estimate", note="sRPE is simulated (RPE x minutes).")


state.page("Load & Fatigue Monitoring", body, "Individual-baseline monitoring of serve, stroke and movement load")
