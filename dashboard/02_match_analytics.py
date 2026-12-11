"""Match Analytics: serve / return statistics, momentum, rally length, how points ended, sets and match thirds."""
from __future__ import annotations

import streamlit as st

from analytics import match_stats as ms
from core import state
from dashboard.common import download_csv
from visualizations import charts


def body(b, f):
    T = state.thresholds()
    m = b.matches[(b.matches["session_id"] == f.match_id) & (b.matches["player_id"] == f.player_id)].iloc[0]
    opp = b.opponents[b.opponents["opponent_id"] == m["opponent_id"]]
    opp_txt = f"{opp['name'].iloc[0]} ({opp['hand'].iloc[0]}, {opp['style'].iloc[0].replace('_', ' ')})" if len(opp) else m["opponent_id"]
    st.subheader(f"{b.player_label(f.player_id)} vs {opp_txt}")
    st.caption(f"{f.match_id} | {m['surface']} | {'Won' if m['won'] else 'Lost'} {m['score']} | {m['duration_min']:.0f} min | "
               f"{int(m['n_points'])} points")
    p_all = ms.match_points(b.points, f.match_id, f.player_id)
    p = state.set_filter(p_all, f)
    if p.empty:
        st.info("No points in the selected set for this match.")
        return
    if f.set_no():
        st.caption(f"Showing set {f.set_no()} only ({len(p)} points).")

    c = st.columns(6)
    d = ms.serve_return(p, "player")
    c[0].metric("Points won", f"{d['Points won']} / {len(p)}")
    c[1].metric("1st serve in", f"{d['1st serve in %']:.0f} %")
    c[2].metric("1st serve won", f"{d['1st serve points won %']:.0f} %")
    c[3].metric("2nd serve won", f"{d['2nd serve points won %']:.0f} %")
    c[4].metric("Break points saved", d["Break points saved"])
    c[5].metric("Break points converted", d["Break points converted"])
    state.provenance("simulated", note="Point-by-point simulation with real scoring (deuce / advantage, tiebreaks).")

    left, right = st.columns([3, 2])
    with left:
        st.dataframe(ms.stat_table(p).astype(str), hide_index=True, width="stretch", height=640)
    with right:
        rb = ms.rally_buckets(p, T["rally"]["short_max"], T["rally"]["medium_max"])
        st.plotly_chart(charts.rally_bars(rb), width="stretch")
        st.plotly_chart(charts.end_breakdown_chart(ms.end_breakdown(p)), width="stretch")

    st.plotly_chart(charts.momentum_chart(ms.momentum(p)), width="stretch")

    a, bcol = st.columns(2)
    with a:
        st.markdown("#### By set")
        st.dataframe(ms.set_split(p_all).round(1), hide_index=True, width="stretch")
    with bcol:
        st.markdown("#### By match third (descriptive)")
        st.dataframe(ms.thirds(p_all).round(1), hide_index=True, width="stretch")
        st.caption("Thirds split the match's points into equal blocks. Late changes can reflect fatigue, tactics or the "
                   "opponent; they are prompts for review.")
    state.provenance("simulated", "algorithmic_estimate")

    with st.expander("Point log"):
        cols = ["point_id", "set_no", "game_score", "set_score", "server", "serve_side", "serve_no", "serve_speed_kmh",
                "serve_target", "rally_length", "winner", "end_type", "end_by", "end_stroke", "break_point", "pressure"]
        st.dataframe(p[cols], hide_index=True, width="stretch", height=360)
        download_csv(p[cols], f"points_{f.match_id}_{f.player_id}.csv")


state.page("Match Analytics", body, "Point-by-point match statistics for the selected player and match")
