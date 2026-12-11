"""Recommendations: traceable rule-based recommendations for coaching and sports-science discussion."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.recommendation_engine import DISCLAIMER
from core import state
from dashboard.common import download_csv, recommendation_card


def body(b, f):
    st.info(DISCLAIMER)
    recs = state.recommendations()
    if not recs:
        st.success("No rule triggered for this dataset. Switch the scenario in Data & Simulation Control to see examples.")
        return
    scope = st.radio("Show", ["All players", "Selected player"], horizontal=True, key="rec_scope")
    cats = sorted({r.category for r in recs})
    pick = st.multiselect("Category", cats, default=cats, key="rec_cat")
    show = [r for r in recs if r.category in pick and (scope == "All players" or r.player_id == f.player_id)]
    c = st.columns(3)
    c[0].metric("Recommendations", f"{len(show)}")
    c[1].metric("High", f"{sum(r.severity == 'high' for r in show)}")
    c[2].metric("Players", f"{len({r.player_id for r in show})}")
    for i, r in enumerate(show):
        recommendation_card(r, b.player_label(r.player_id), expanded=i == 0)
    state.provenance("algorithmic_estimate", note="Rules R1-R7 in analytics/recommendation_engine.py; thresholds in "
                     "config/scoring.yaml.")
    df = pd.DataFrame([{"id": r.id, "player_id": r.player_id, "category": r.category, "severity": r.severity,
                        "observation": r.observation, "intervention": r.suggested_intervention,
                        "monitoring_plan": r.monitoring_plan} for r in show])
    if len(df):
        download_csv(df, "recommendations.csv")


state.page("Recommendations", body, "Rule-based, traceable recommendations")
