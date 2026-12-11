"""Squad report: match-day results, serve / return summary, monitoring board and recommendations."""
from __future__ import annotations

import pandas as pd

from analytics import pipeline
from reports.pdf_base import SECTIONS
from reports.report_model import Report

OBS, ALG, INT = SECTIONS


def build_squad_report(b, match_id: str, thresholds: dict, scoring: dict, squad: pd.DataFrame | None = None,
                       monitoring: tuple | None = None, movement: pd.DataFrame | None = None,
                       recs: list | None = None) -> Report:
    squad = squad if squad is not None else pipeline.squad_matches(b, match_id)
    status, _, _ = monitoring if monitoring is not None else pipeline.monitoring(b, scoring)
    recs = recs if recs is not None else pipeline.recommendations(b, thresholds, scoring)
    rep = Report(f"Squad report - match day {match_id}", dict(b.meta))

    res = squad[["player_id", "opponent_id", "result", "score", "duration_min", "points_won_pct", "first_in_pct",
                 "first_won_pct", "second_won_pct", "aces", "double_faults", "winners", "unforced_errors"]].round(1)
    rep.add(OBS, "kv", [("Matches", str(len(squad))), ("Won", str(int((squad["result"] == "W").sum()))),
                        ("Average duration", f"{squad['duration_min'].mean():.0f} min")])
    rep.add(OBS, "h", "Results and serve statistics")
    rep.add(OBS, "table", res)
    rep.csv_tables["results"] = res
    if movement is not None and len(movement):
        mv = movement[["player_id", "Distance (m)", "Max speed (m/s)", "High-intensity movements"]].round(1)
        rep.add(OBS, "h", "Court movement")
        rep.add(OBS, "table", mv)
        rep.csv_tables["movement"] = mv

    st = status[["player_id", "name", "status", "n_flags", "max_directional_z", "rules"]].round(2)
    rep.add(ALG, "h", "Monitoring board (individual baselines)")
    rep.add(ALG, "table", st)
    rep.csv_tables["monitoring"] = st

    if not recs:
        rep.add(INT, "p", "No recommendation rule triggered for this dataset.")
    for r in recs:
        rep.add(INT, "h", f"{r.player_id} [{r.severity}] {r.category}: {r.rule}")
        rep.add(INT, "p", r.observation)
        rep.add(INT, "p", f"Suggested intervention: {r.suggested_intervention}")
    if recs:
        rep.csv_tables["recommendations"] = pd.DataFrame([{"id": r.id, "player_id": r.player_id, "severity": r.severity,
                                                           "observation": r.observation} for r in recs])
    return rep
