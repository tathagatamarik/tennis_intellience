"""Bundle-level analytics entry points (pure functions; the UI caches them)."""
from __future__ import annotations

import pandas as pd

from analytics import match_stats, monitoring as mon, stroke_engine
from analytics.recommendation_engine import RecContext, run_rules


def daily(b, scoring: dict) -> pd.DataFrame:
    return mon.daily_table(b.load_history, b.strokes, b.thermal, b.sessions, scoring["scorecards"]["ideal_serve_lag_ms"])


def monitoring(b, scoring: dict):
    return mon.monitoring_board(daily(b, scoring), b.players, scoring)


def scorecards(b, scoring: dict) -> pd.DataFrame:
    return stroke_engine.scorecards(b.strokes, b.sessions, scoring)


def squad_matches(b, session_id: str | None = None) -> pd.DataFrame:
    return match_stats.squad_match_table(b.matches, b.points, session_id or b.match_session_id)


def recommendations(b, thresholds: dict, scoring: dict) -> list:
    _, _, z = monitoring(b, scoring)
    ctx = RecContext(players=b.players, matches=b.matches, points=b.points, shots=b.shots, tracking=b.tracking,
                     load_history=b.load_history, zscores=z, cards=scorecards(b, scoring),
                     match_session_id=b.match_session_id, thresholds=thresholds, scoring=scoring)
    return run_rules(ctx)
