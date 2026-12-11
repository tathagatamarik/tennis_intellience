"""Player report: match statistics, movement, stroke scorecards, monitoring, thermal and recommendations."""
from __future__ import annotations

import pandas as pd

from analytics import match_stats as ms, movement_engine as me, pipeline, stroke_engine as se, thermal_engine as te
from reports.pdf_base import SECTIONS
from reports.report_model import Report, fmt

OBS, ALG, INT = SECTIONS


def build_player_report(b, player_id: str, match_id: str, thresholds: dict, scoring: dict,
                        monitoring: tuple | None = None, cards: pd.DataFrame | None = None,
                        recs: list | None = None) -> Report:
    status, flags, z = monitoring if monitoring is not None else pipeline.monitoring(b, scoring)
    cards = cards if cards is not None else pipeline.scorecards(b, scoring)
    recs = recs if recs is not None else pipeline.recommendations(b, thresholds, scoring)
    pl = b.player(player_id)
    m = b.matches[(b.matches["session_id"] == match_id) & (b.matches["player_id"] == player_id)].iloc[0]
    rep = Report(f"Player report - {b.player_label(player_id)} - {match_id}", dict(b.meta))

    # observed / simulated
    rep.add(OBS, "kv", [("Player", b.player_label(player_id)),
                        ("Profile", f"{pl['hand']}-handed, {pl['backhand']} backhand, {str(pl['style']).replace('_', ' ')}"),
                        ("Match", f"{match_id} vs {m['opponent_id']} on {m['surface']}"),
                        ("Result", f"{'Won' if m['won'] else 'Lost'} {m['score']} in {m['duration_min']:.0f} min")])
    p = ms.match_points(b.points, match_id, player_id)
    stats = ms.stat_table(p).astype(str)
    rep.add(OBS, "h", "Match statistics")
    rep.add(OBS, "table", stats, 30)
    rep.csv_tables["match_statistics"] = stats
    rb = ms.rally_buckets(p, thresholds["rally"]["short_max"], thresholds["rally"]["medium_max"]).round(1)
    rep.add(OBS, "h", "Points won by rally length")
    rep.add(OBS, "table", rb)
    rep.csv_tables["rally_length"] = rb
    tr = me.match_tracking(b.tracking, match_id, player_id)
    if not tr.empty:
        mv = me.movement_summary(tr, thresholds, float(b.meta.get("tracking_hz", 10)))
        rep.add(OBS, "h", "Court movement (in-point tracking)")
        rep.add(OBS, "kv", [(k, fmt(v, 1)) for k, v in mv.items() if not k.startswith("Zone")])
        rep.csv_tables["movement"] = pd.DataFrame([mv])

    # algorithmic estimates
    labels = se.dimensions(scoring)
    pc = cards[cards["player_id"] == player_id]
    rec14 = pc[pc["day_index"] >= -13][list(labels)].mean()
    pri = pc[(pc["day_index"] >= -34) & (pc["day_index"] <= -15)][list(labels)].mean()
    sc = pd.DataFrame({"dimension": list(labels.values()), "last_14_days": rec14.round(1).values, "prior": pri.round(1).values})
    rep.add(ALG, "h", "Stroke scorecards (0-100)")
    rep.add(ALG, "table", sc)
    rep.add(ALG, "p", scoring["scorecards"]["label_text"])
    rep.csv_tables["scorecards"] = sc
    th = ms.thirds(p).round(1)
    rep.add(ALG, "h", "Match thirds (descriptive)")
    rep.add(ALG, "table", th)
    rep.csv_tables["match_thirds"] = th
    srow = status[status["player_id"] == player_id]
    rep.add(ALG, "h", "Monitoring status")
    rep.add(ALG, "kv", [("Status", srow["status"].iloc[0] if len(srow) else "n/a"),
                        ("Rules", (srow["rules"].iloc[0] or "none") if len(srow) else "n/a")])
    pz = z[z["player_id"] == player_id][["label", "current", "baseline_mean", "z"]].round(2)
    rep.add(ALG, "table", pz)
    rep.csv_tables["monitoring"] = pz
    tsid = match_id if ((b.thermal["player_id"] == player_id) & (b.thermal["session_id"] == match_id)).any() else None
    if tsid:
        cmp = te.compare_to_baseline(te.session_regions(b.thermal, player_id, tsid), b.thermal, player_id)
        t = cmp[["region", "side_diff_c", "baseline_mean_c", "above_baseline_c", "observation"]].round(2)
        rep.add(ALG, "h", "Thermal (dominant minus non-dominant, degC)")
        rep.add(ALG, "table", t)
        rep.csv_tables["thermal"] = t

    # interpretation
    for e in flags.get(player_id, []):
        rep.add(INT, "p", e["plain_language_text"])
    mine = [r for r in recs if r.player_id == player_id]
    if not mine:
        rep.add(INT, "p", "No recommendation rule triggered for this player.")
    for r in mine:
        rep.add(INT, "h", f"[{r.severity}] {r.category}: {r.rule}")
        rep.add(INT, "p", f"Observation: {r.observation}")
        rep.add(INT, "p", f"Suggested intervention: {r.suggested_intervention}")
        rep.add(INT, "p", f"Monitoring plan: {r.monitoring_plan}")
    if mine:
        rep.csv_tables["recommendations"] = pd.DataFrame([{"id": r.id, "severity": r.severity, "observation": r.observation,
                                                           "intervention": r.suggested_intervention} for r in mine])
    return rep
