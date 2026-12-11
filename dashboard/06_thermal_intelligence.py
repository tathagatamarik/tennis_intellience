"""Thermal Intelligence: body-region surface temperature, dominant-side difference against the player's own baseline."""
from __future__ import annotations

import streamlit as st

from analytics import thermal_engine as te
from core import state
from visualizations import thermal_charts as tc


def body(b, f):
    st.info(te.THERMAL_CAPTION)
    th = b.thermal[b.thermal["player_id"] == f.player_id]
    sids = th.sort_values("day_index", ascending=False)["session_id"].astype(str).unique().tolist()
    if not sids:
        st.info("No thermal captures for this player.")
        return
    default = b.match_session_id if b.match_session_id in sids else sids[0]
    sid = st.selectbox("Thermal session", sids, index=sids.index(default), key="th_sess")
    t = te.session_regions(b.thermal, f.player_id, sid)
    cmp = te.compare_to_baseline(t, b.thermal, f.player_id)
    st.subheader(f"{b.player_label(f.player_id)} | {sid} | {t['date'].iloc[0]}")

    left, right = st.columns([2, 3])
    with left:
        value = st.radio("Colour by", ["delta_c", "post_c"], horizontal=True, key="th_val",
                         format_func={"delta_c": "Post minus pre", "post_c": "Post-session"}.get)
        st.plotly_chart(tc.body_map(t, value), width="stretch")
    with right:
        st.plotly_chart(tc.side_bars(cmp), width="stretch")
        st.dataframe(cmp[["region", "post_dom_c", "post_nondom_c", "side_diff_c", "baseline_mean_c", "above_baseline_c",
                          "observation"]].round(2), hide_index=True, width="stretch")
    obs = te.observations(cmp)
    for o in obs:
        st.markdown(f"<div class='fi-card'>{o}</div>", unsafe_allow_html=True)
    state.provenance("simulated", note="Simulated pre / post infrared captures under a standardised protocol (see HARDWARE_INTEGRATION.md).")

    st.markdown("#### Shoulder trend")
    tr = te.trend(b.thermal, f.player_id, "shoulder")
    bl = te.baseline_diff(b.thermal, f.player_id)
    bs = bl[bl["region"] == "shoulder"]
    st.plotly_chart(tc.shoulder_trend(tr, float(bs["baseline_mean_c"].iloc[0]) if len(bs) else float("nan"),
                                      float(bs["baseline_sd_c"].iloc[0]) if len(bs) else 0.0), width="stretch")
    state.provenance("simulated", "algorithmic_estimate")


state.page("Thermal Intelligence", body, "Surface-temperature research indicator (simulated)")
