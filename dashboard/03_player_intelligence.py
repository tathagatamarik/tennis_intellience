"""Player Intelligence: profile, season trend across matches, court movement and positioning for the selected match."""
from __future__ import annotations

import streamlit as st

from analytics import match_stats as ms, movement_engine as me
from core import state
from dashboard.common import fmt, status_badge
from visualizations import charts
from visualizations.court import add_heatmap, court_figure


def body(b, f):
    T = state.thresholds()
    pl = b.player(f.player_id)
    status, flags, _ = state.monitoring()
    srow = status[status["player_id"] == f.player_id]
    st.subheader(b.player_label(f.player_id))
    st.markdown(
        f"{'Right' if pl['hand'] == 'R' else 'Left'}-handed, {pl['backhand']} backhand, "
        f"{pl['style'].replace('_', ' ')} | age {int(pl['age'])} | {pl['height_cm']:.0f} cm | rating {pl['rating']:.0f} &nbsp; "
        + (status_badge(srow["status"].iloc[0]) if len(srow) else ""), unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Typical serve speed", f"{pl['serve_speed_kmh']:.0f} km/h")
    c[1].metric("Peak movement speed (profile)", f"{pl['move_speed_ms']:.2f} m/s")
    c[2].metric("Endurance index", f"{pl['endurance']:.2f}")
    c[3].metric("Monitoring flags", f"{len(flags.get(f.player_id, []))}")
    state.provenance("simulated", note="Simulated player profile.")

    st.markdown("#### Across the simulated matches")
    tr = ms.season_trend(b.matches, b.points, f.player_id)
    st.plotly_chart(charts.season_trend_chart(tr, {"first_in_pct": "1st serve in %", "first_won_pct": "1st serve won %",
                                                   "second_won_pct": "2nd serve won %", "points_won_pct": "Points won %"}),
                    width="stretch")
    st.dataframe(tr.round(1), hide_index=True, width="stretch")

    st.markdown(f"#### Court movement in {b.match_session_id}")
    trk = me.match_tracking(b.tracking, b.match_session_id, f.player_id)
    if trk.empty:
        st.info("Court tracking is stored for the selected match day only.")
        return
    hz = float(b.meta.get("tracking_hz", 10))
    sm = me.movement_summary(trk, T, hz)
    c = st.columns(5)
    c[0].metric("Distance", fmt(sm["Distance (m)"], 0, " m"))
    c[1].metric("Distance per point", fmt(sm["Distance per point (m)"], 1, " m"))
    c[2].metric("Max speed", fmt(sm["Max speed (m/s)"], 2, " m/s"))
    c[3].metric("High-intensity movements", f"{sm['High-intensity movements']}")
    c[4].metric("Time behind baseline", fmt(sm["Time behind baseline %"], 0, " %"))
    left, right = st.columns([2, 3])
    with left:
        fig = court_figure(560, "Positioning heatmap (in-point time)")
        h, xe, ye = me.heatmap(trk)
        st.plotly_chart(add_heatmap(fig, h, xe, ye), width="stretch")
    with right:
        st.plotly_chart(charts.zone_bars(me.zone_table(trk, T)), width="stretch")
        opp = me.match_tracking(b.tracking, b.match_session_id, f.player_id, "opponent")
        if not opp.empty:
            so = me.movement_summary(opp, T, hz)
            st.markdown("**Player vs opponent (same match)**")
            st.dataframe({"metric": ["Distance (m)", "Max speed (m/s)", "High-intensity movements"],
                          "player": [round(sm["Distance (m)"]), round(sm["Max speed (m/s)"], 2), sm["High-intensity movements"]],
                          "opponent": [round(so["Distance (m)"]), round(so["Max speed (m/s)"], 2), so["High-intensity movements"]]},
                         hide_index=True, width="stretch")
    state.provenance("simulated", "algorithmic_estimate",
                     note="10 Hz simulated positions during points (between-point walking is not tracked). "
                          f"High-intensity movement: speed >= {T['movement']['hi_speed_ms']} m/s or |acc| >= "
                          f"{T['movement']['hi_accel_ms2']} m/s2 for >= {T['movement']['min_duration_s']} s.")


state.page("Player Intelligence", body, "Profile, results trend and court movement")
