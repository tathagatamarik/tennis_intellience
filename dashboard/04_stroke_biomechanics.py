"""Stroke & Biomechanics: wrist / trunk IMU stroke features, scorecards, raw windows and early-vs-late comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import stroke_engine as se
from core import state
from visualizations import charts

FEATURES = {"racket_speed_kmh": "Racket-speed proxy (km/h)", "wrist_angvel_dps": "Wrist angular velocity (deg/s)",
            "pronation_dps": "Forearm pronation velocity (deg/s)", "impact_shock_g": "Impact shock (g)",
            "sweet_spot_proxy": "Sweet-spot proxy (0-1)", "swing_time_ms": "Swing time (ms)",
            "trunk_rot_dps": "Trunk rotation velocity (deg/s)", "sequencing_lag_ms": "Trunk-to-wrist lag (ms)",
            "knee_drive_g": "Knee-drive proxy (g)"}


def body(b, f):
    S = state.scoring()
    labels = se.dimensions(S)
    cards = state.scorecards()
    st.info(se.SENSOR_NOTE)

    sess = b.sessions[b.sessions["session_id"] == f.sensor_session_id].iloc[0]
    st.subheader(f"{b.player_label(f.player_id)} | {f.sensor_session_id} · {sess['type']} · {sess['label']} · {sess['date']}")
    strokes = b.strokes[(b.strokes["player_id"] == f.player_id) & (b.strokes["session_id"] == f.sensor_session_id)]
    strokes = state.set_filter(strokes, f)
    if strokes.empty:
        st.info("No strokes for this player in the selected session / set.")
        return
    agg = se.session_aggregates(strokes, S["scorecards"]["ideal_serve_lag_ms"])
    row = agg.iloc[0] if len(agg) else pd.Series(dtype=float)
    scores = se.score_session(row, S) if len(agg) else {}
    mix = strokes["stroke"].value_counts()
    c = st.columns(6)
    c[0].metric("Strokes detected", f"{len(strokes)}")
    for i, s in enumerate(("serve", "forehand", "backhand", "volley")):
        c[i + 1].metric(s.capitalize() + "s", f"{int(mix.get(s, 0))}")
    c[5].metric("Serve speed proxy", f"{row.get('serve_racket_mean', np.nan):.0f} km/h" if np.isfinite(row.get("serve_racket_mean", np.nan)) else "n/a")
    state.provenance("simulated", "algorithmic_estimate", note="Stroke events and features from simulated 200 Hz IMUs.")

    left, right = st.columns([2, 3])
    with left:
        sq = cards[cards["session_id"] == f.sensor_session_id]
        ref = {k: float(sq[k].median()) for k in labels if k in sq}
        st.plotly_chart(charts.radar(scores, labels, ref), width="stretch")
        st.caption(S["scorecards"]["label_text"])
    with right:
        feat = st.selectbox("Feature", list(FEATURES), format_func=FEATURES.get, key="bio_feat")
        st.plotly_chart(charts.stroke_distribution(strokes, feat, FEATURES[feat]), width="stretch")

    with st.expander("How each score is built (feature values and reference bands)"):
        if len(agg):
            st.dataframe(se.breakdown(row, S).round(3), hide_index=True, width="stretch")
        st.caption("Each feature maps linearly from its 'poor' value (score 0) to its 'good' value (score 100) and is "
                   "clipped; a dimension is the mean of its features. Reference bands are configurable in config/scoring.yaml.")

    st.markdown("#### Scorecard trend (all sessions)")
    st.plotly_chart(charts.score_trend(cards, f.player_id, labels), width="stretch")

    a, bcol = st.columns(2)
    with a:
        st.markdown("#### Raw IMU window")
        ids = b.imu_windows["stroke_id"].astype(str).unique()
        own = strokes[strokes["stroke_id"].astype(str).isin(ids)]
        if own.empty:
            st.info("No stored raw windows for this player / session.")
        else:
            opts = own.sort_values(["stroke", "t"])
            sid = st.selectbox("Stroke", opts["stroke_id"].astype(str).tolist(), key="bio_win",
                               format_func=lambda s: f"{s} · {opts.set_index('stroke_id').loc[s, 'stroke']}")
            w = b.imu_windows[b.imu_windows["stroke_id"].astype(str) == sid].sort_values("t_rel")
            st.plotly_chart(charts.imu_window_chart(w), width="stretch")
            st.caption("Window of +/- 0.4 s around impact. gz: wrist flexion-extension, gx: pronation-supination.")
    with bcol:
        st.markdown("#### Early vs late in the session")
        fc = se.fatigue_comparison(b.strokes[(b.strokes["player_id"] == f.player_id) & (b.strokes["session_id"] == f.sensor_session_id)])
        if fc.empty:
            st.info("Not enough strokes to compare segments.")
        else:
            st.plotly_chart(charts.fatigue_bars(fc), width="stretch")
            st.caption("Descriptive comparison of feature means; not a fatigue measurement.")
    state.provenance("simulated", "algorithmic_estimate")


state.page("Stroke & Biomechanics", body, "Wrist and trunk IMU stroke analytics")
