"""Tactical Analytics: serve placement, landing maps, return depth, groundstroke direction, serve +1, pressure, insights."""
from __future__ import annotations

import streamlit as st

from analytics import match_stats as ms, tactical_engine as te
from core import state
from visualizations import charts
from visualizations.court import add_points, court_figure
from visualizations.theme import STROKE, WHO


def body(b, f):
    T = state.thresholds()
    p = state.set_filter(ms.match_points(b.points, f.match_id, f.player_id), f)
    s = ms.match_shots(b.shots, f.match_id, f.player_id)
    s = s[s["point_id"].isin(p["point_id"])]
    hand = b.player(f.player_id)["hand"]
    st.subheader(f"{b.player_label(f.player_id)} | {f.match_id}" + (f" | set {f.set_no()}" if f.set_no() else ""))
    if p.empty:
        st.info("No points for this selection.")
        return

    ins = te.insights(p, s, hand, T)
    if ins:
        st.markdown("#### Insights")
        for i in ins:
            st.markdown(f"<div class='fi-card'>{i}</div>", unsafe_allow_html=True)
        state.provenance("algorithmic_estimate", note="Rule-based summaries (config/thresholds.yaml).")

    a, bcol = st.columns([2, 3])
    with a:
        who = st.radio("Serves by", ["player", "opponent"], horizontal=True, key="tac_who")
        lands = te.serve_landings(s, who)
        lands = lands[lands["result"] != "fault"]
        half = "far" if who == "player" else "near"
        fig = court_figure(520, f"Serve landing points ({who})", half=half)
        for res, col in (("in", WHO[who]), ("winner", "#F0E442")):
            d = lands[lands["result"] == res]
            add_points(fig, d.assign(lbl=d["direction"] + " · " + d["speed_kmh"].round(0).astype(str) + " km/h"),
                       "land_x", "land_y", col, "ace / unreturned" if res == "winner" else "in play", 7, "lbl")
        st.plotly_chart(fig, width="stretch")
    with bcol:
        sp = te.serve_placement(p, who)
        st.plotly_chart(charts.placement_bars(sp), width="stretch")
        st.dataframe(sp.round(1), hide_index=True, width="stretch")
    state.provenance("simulated")

    a, bcol = st.columns(2)
    with a:
        sd = te.shot_direction(s)
        if not sd.empty:
            st.plotly_chart(charts.direction_bars(sd), width="stretch")
            st.dataframe(sd.round(1), hide_index=True, width="stretch")
    with bcol:
        stroke = st.radio("Groundstroke landings", ["forehand", "backhand"], horizontal=True, key="tac_gs")
        g = s[(s["hitter"] == "player") & (s["stroke"] == stroke) & (s["result"].isin(["in", "winner"]))]
        fig = court_figure(460, f"{stroke.capitalize()} landing points", half="far")
        add_points(fig, g.assign(lbl=g["direction"] + " · " + g["depth"].astype(str)), "land_x", "land_y", STROKE[stroke],
                   stroke, 6, "lbl", 0.6)
        st.plotly_chart(fig, width="stretch")

    a, bcol, ccol = st.columns(3)
    with a:
        st.markdown("**Return outcomes**")
        st.dataframe(te.return_depth(s).round(1), hide_index=True, width="stretch")
    with bcol:
        st.markdown("**Serve + 1 (server's first rally shot)**")
        st.dataframe(te.serve_plus_one(p, s).round(1), hide_index=True, width="stretch")
    with ccol:
        st.markdown("**Pressure situations**")
        st.dataframe(te.pressure_table(p).round(1), hide_index=True, width="stretch")
    bh = te.backhand_under_rally(p, s, T["tactical"]["long_rally_min"])
    tg = te.opponent_targeting(s, hand)
    st.caption(f"Backhand unforced-error rate: {100 * bh['rate_short']:.1f} % of backhands before shot "
               f"{T['tactical']['long_rally_min']}, {100 * bh['rate_long']:.1f} % from shot {T['tactical']['long_rally_min']} on "
               f"({bh['bh_long']} backhands). Opponent groundstrokes to this player's backhand side: {tg['to_backhand_pct']:.0f} %."
               if bh["bh_short"] and bh["bh_long"] else "Too few backhands for a rally-length comparison.")
    state.provenance("simulated", "algorithmic_estimate")


state.page("Tactical Analytics", body, "Serve, return and rally patterns")
