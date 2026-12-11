"""Rule-based, traceable recommendations.

Each rule implements evaluate(context) -> list[Recommendation]. Interventions stay within coaching, technique,
conditioning and load-management discussion; anything touching health is routed to qualified medical and
sports-science staff. A learned recommender can be added later behind the same Rule protocol.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from analytics import match_stats, movement_engine, tactical_engine

DISCLAIMER = ("Rule-based recommendation on simulated data for coaching and sports-science discussion. "
              "It is not a medical assessment and does not estimate the chance of injury.")
REFERRAL = "Discuss with the medical / physiotherapy team before changing the plan; they decide on any follow-up."


@dataclass
class Recommendation:
    id: str
    rule: str
    player_id: str
    category: str
    severity: str
    observation: str
    triggering_metrics: list[dict]
    why_it_matters: str
    suggested_intervention: str
    monitoring_plan: str
    provenance: str = "algorithmic_estimate"
    disclaimer: str = DISCLAIMER


@dataclass
class RecContext:
    players: pd.DataFrame
    matches: pd.DataFrame
    points: pd.DataFrame
    shots: pd.DataFrame
    tracking: pd.DataFrame
    load_history: pd.DataFrame
    zscores: pd.DataFrame            # long table from monitoring_board
    cards: pd.DataFrame              # per-session scorecards
    match_session_id: str
    thresholds: dict
    scoring: dict
    cache: dict = field(default_factory=dict)

    def z(self, pid: str, var: str) -> float:
        r = self.zscores[(self.zscores["player_id"] == pid) & (self.zscores["variable"] == var)]
        return float(r["z"].iloc[0]) if len(r) and np.isfinite(r["z"].iloc[0]) else float("nan")

    def zrow(self, pid: str, var: str) -> dict:
        r = self.zscores[(self.zscores["player_id"] == pid) & (self.zscores["variable"] == var)]
        if r.empty:
            return {"metric": var, "value": np.nan}
        r = r.iloc[0]
        return {"metric": r["label"], "current": round(float(r["current"]), 3), "baseline_mean": round(float(r["baseline_mean"]), 3)
                if np.isfinite(r["baseline_mean"]) else np.nan, "z": round(float(r["z"]), 2) if np.isfinite(r["z"]) else np.nan}


class Rule(Protocol):
    rule_id: str

    def evaluate(self, ctx: RecContext) -> list[Recommendation]: ...


def _pids(ctx: RecContext) -> list[str]:
    return ctx.players["player_id"].astype(str).tolist()


class ServeVolumeRule:
    rule_id = "R1_serve_volume"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        out = []
        for pid in _pids(ctx):
            z = ctx.z(pid, "serves_7d")
            if np.isfinite(z) and z >= R["serve_volume_z"]:
                m = [ctx.zrow(pid, "serves_7d"), ctx.zrow(pid, "srpe_7d"), ctx.zrow(pid, "shoulder_side_diff")]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "workload", "high" if z >= 2.5 else "medium",
                    f"Serve count over the last 7 days is {m[0]['current']:.0f}, {z:.1f} SD above this player's own baseline.",
                    m, "A rapid rise in serve volume concentrates repetitive load on the serving arm and trunk; planned "
                       "progressions are easier to absorb than spikes.",
                    "Review the serve-practice plan with the coach and S&C: spread serve volume across the week, cap "
                    "baskets in the next sessions and keep shoulder / trunk conditioning in the programme. " + REFERRAL,
                    "Track daily serve count, serve racket-speed proxy and dominant-shoulder thermal difference for 10 days."))
        return out


class ServeMechanicsRule:
    rule_id = "R2_serve_mechanics"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        recent = ctx.cache.setdefault("recent_scores", _window(ctx.cards, -6, 0))
        out = []
        for pid in _pids(ctx):
            zl, zs = ctx.z(pid, "serve_lag_cv"), ctx.z(pid, "serve_speed")
            kc = recent.loc[pid, "kinetic_chain"] if pid in recent.index else np.nan
            if np.isfinite(zl) and zl >= R["serve_mechanics_lag_z"] and \
                    ((np.isfinite(zs) and zs <= R["serve_mechanics_speed_z"]) or (np.isfinite(kc) and kc <= R["kinetic_chain_score_max"])):
                m = [ctx.zrow(pid, "serve_lag_cv"), ctx.zrow(pid, "serve_speed"),
                     {"metric": "Kinetic-chain score (last 7 days)", "current": round(float(kc), 1)}]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "technique", "high" if zl >= 2.5 else "medium",
                    "Trunk-to-wrist sequencing on the serve has become more variable while the serve racket-speed proxy "
                    "has dropped against this player's own baseline.", m,
                    "Consistent proximal-to-distal sequencing lets the trunk contribute speed so the arm does less of the "
                    "work; more variable timing with lower speed is worth a technical look.",
                    "Coach-led serve review with video: toss consistency, trunk rotation timing and leg drive. Reduce "
                    "maximal-effort serving until the review is done. " + REFERRAL,
                    "Re-check sequencing variability and serve speed in the next two serve sessions."))
        return out


class ShoulderThermalRule:
    rule_id = "R3_shoulder_thermal_observation"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        out = []
        for pid in _pids(ctx):
            z = ctx.z(pid, "shoulder_side_diff")
            if np.isfinite(z) and z >= R["thermal_z"]:
                m = [ctx.zrow(pid, "shoulder_side_diff"), ctx.zrow(pid, "serves_7d")]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "thermal_observation", "medium",
                    "The dominant-shoulder surface-temperature difference after sessions is above this player's own baseline.",
                    m, "Tennis players normally show a warmer dominant side; a change from the player's own pattern can "
                       "accompany a change in load. Skin temperature cannot establish injury or inflammation.",
                    "Share the observation with the medical / physiotherapy team, who decide whether any assessment is "
                    "needed. Keep the thermal capture protocol identical so readings stay comparable.",
                    "Repeat standardised pre / post thermal captures for the next 5 sessions."))
        return out


class BackhandRallyRule:
    rule_id = "R4_backhand_extended_rallies"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        long_min = ctx.thresholds["tactical"]["long_rally_min"]
        ms = ctx.matches.sort_values("session_id")
        out = []
        for pid in _pids(ctx):
            sids = ms[ms["player_id"].astype(str) == pid]["session_id"].astype(str).tolist()
            if len(sids) < 6:
                continue
            recent, base = sids[-3:], sids[:3]
            def agg(ss):
                p = ctx.points[(ctx.points["player_id"].astype(str) == pid) & ctx.points["session_id"].astype(str).isin(ss)]
                s = ctx.shots[(ctx.shots["player_id"].astype(str) == pid) & ctx.shots["session_id"].astype(str).isin(ss)]
                return tactical_engine.backhand_under_rally(p, s, long_min)
            r, b = agg(recent), agg(base)
            if r["bh_long"] < R["backhand_min_long_bh"] or not np.isfinite(r["rate_short"]) or not np.isfinite(b["rate_long"]):
                continue
            if r["rate_long"] >= R["backhand_ratio_long_vs_short"] * max(r["rate_short"], 1e-6) and \
                    r["rate_long"] >= R["backhand_ratio_vs_baseline"] * max(b["rate_long"], 1e-6):
                m = [{"metric": "Backhand UE rate, extended rallies (last 3 matches)", "current": round(100 * r["rate_long"], 1), "unit": "% of backhands"},
                     {"metric": "Backhand UE rate, earlier in rallies (last 3 matches)", "current": round(100 * r["rate_short"], 1), "unit": "% of backhands"},
                     {"metric": "Backhand UE rate, extended rallies (first 3 matches)", "current": round(100 * b["rate_long"], 1), "unit": "% of backhands"},
                     {"metric": "Backhands in extended rallies (last 3 matches)", "current": r["bh_long"]}]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "tactical", "medium",
                    f"Backhand unforced errors in rallies of {long_min}+ shots are {r['rate_long'] / max(r['rate_short'], 1e-6):.1f}x "
                    "the rate earlier in rallies and well above this player's earlier matches.", m,
                    "Opponents can exploit a wing that breaks down under rally pressure; points that reach 5+ shots are "
                    "where this player is currently losing control.",
                    "Rally-tolerance drills on the backhand (cross-court patterns at 70-80 % pace, height and margin over the "
                    "net), plus a tactical plan for neutralising with the slice or running around when pinned.",
                    "Track backhand UE rate by rally length in the next 3 matches and in live-ball drills."))
        return out


class LateMatchRule:
    rule_id = "R5_late_match_decline"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        out = []
        for pid in _pids(ctx):
            p = match_stats.match_points(ctx.points, ctx.match_session_id, pid)
            if len(p) < 90:
                continue
            th = match_stats.thirds(p)
            a, c = th.iloc[0], th.iloc[2]
            # Required: first-serve speed drop (many serves per third -> low noise).
            # Supporting (at least one): first-serve percentage drop or unforced-error rate increase.
            speed_drop = np.isfinite(a["Avg 1st serve km/h"]) and c["Avg 1st serve km/h"] <= (1 - R["late_speed_drop"]) * a["Avg 1st serve km/h"]
            sig = []
            if np.isfinite(a["1st serve in %"]) and a["1st serve in %"] - c["1st serve in %"] >= R["late_first_serve_drop_pp"]:
                sig.append("first-serve percentage")
            if np.isfinite(a["UE per 100 rally shots"]) and a["UE per 100 rally shots"] > 0 and \
                    c["UE per 100 rally shots"] >= (1 + R["late_ue_rate_increase"]) * a["UE per 100 rally shots"]:
                sig.append("unforced-error rate")
            if speed_drop and len(sig) >= R["late_min_supporting"]:
                sig = ["first-serve speed"] + sig
                m = [{"metric": f"{k} (first third -> final third)", "first_third": round(float(a[k]), 1), "final_third": round(float(c[k]), 1)}
                     for k in ("1st serve in %", "Avg 1st serve km/h", "UE per 100 rally shots")]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "conditioning", "medium",
                    f"In the selected match the final third of points showed a drop in {', '.join(sig)} compared with the first third.",
                    m, "A late-match decline across several markers is consistent with fatigue; it can also reflect tactics "
                       "or the opponent, so it is a prompt for review rather than a conclusion.",
                    "Review match-specific conditioning (repeated-effort capacity, longer interval blocks), between-point and "
                    "changeover routines, and in-match hydration and fuelling with the performance staff.",
                    "Compare first-third vs final-third markers in the next 2-3 matches; add an end-of-session serve block "
                    "in training to rehearse serving under fatigue."))
        return out


class MovementDeclineRule:
    rule_id = "R6_movement_decline"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        out = []
        for pid in _pids(ctx):
            z = ctx.z(pid, "peak_speed_7d")
            slope = weekly_peak_slope(ctx.load_history, pid)
            if np.isfinite(z) and z <= R["movement_z"] and np.isfinite(slope) and slope < 0:
                m = [ctx.zrow(pid, "peak_speed_7d"), {"metric": "Weekly peak speed slope (4 weeks)", "current": round(slope, 3),
                                                     "unit": "m/s per week"}, ctx.zrow(pid, "hi_moves_7d")]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "movement", "medium",
                    "Peak court-movement speed has fallen below this player's own baseline with a downward weekly trend.",
                    m, "Court coverage depends on first-step speed and repeated changes of direction; a gradual decline "
                       "can come from accumulated fatigue, reduced speed exposure or a change in conditioning.",
                    "Review recent recovery, sleep and the share of speed / agility work with the S&C coach; add short, "
                    "high-quality footwork and acceleration blocks with full recovery. " + REFERRAL,
                    "Monitor weekly peak speed and high-intensity movement counts for 3 weeks."))
        return out


class ImprovementRule:
    rule_id = "R7_technique_improvement"

    def evaluate(self, ctx):
        R = ctx.scoring["recommendations"]
        rec = _window(ctx.cards, -13, 0)
        pri = _window(ctx.cards, -34, -15)
        out = []
        for pid in _pids(ctx):
            if pid not in rec.index or pid not in pri.index:
                continue
            gains = {d: rec.loc[pid, d] - pri.loc[pid, d] for d in ("serve_consistency", "kinetic_chain", "forehand_quality",
                                                                   "backhand_quality", "swing_rhythm") if d in rec.columns}
            up = {d: g for d, g in gains.items() if np.isfinite(g) and g >= R["improvement_points"]}
            if len(up) >= 2:
                m = [{"metric": f"{d} score (last 14 d vs prior)", "recent": round(float(rec.loc[pid, d]), 1),
                      "prior": round(float(pri.loc[pid, d]), 1), "change": round(float(g), 1)} for d, g in up.items()]
                out.append(Recommendation(
                    f"{self.rule_id}-{pid}", self.rule_id, pid, "technique", "info",
                    f"Consistency scores improved after the recent technical block ({', '.join(up)}).", m,
                    "Confirms the technical work is transferring to more repeatable strokes in the sensor data.",
                    "Keep the current technical emphasis and progress to match-like pressure (live-ball and scoring drills).",
                    "Check that the gains hold in the next two matches."))
        return out


RULES: list[Rule] = [ServeVolumeRule(), ServeMechanicsRule(), ShoulderThermalRule(), BackhandRallyRule(), LateMatchRule(),
                     MovementDeclineRule(), ImprovementRule()]


def run_rules(ctx: RecContext, rules: list[Rule] | None = None) -> list[Recommendation]:
    out = []
    for r in rules or RULES:
        out += r.evaluate(ctx)
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(out, key=lambda x: (order.get(x.severity, 3), x.player_id, x.rule))


def _window(cards: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    if cards is None or cards.empty:
        return pd.DataFrame()
    d = cards[(cards["day_index"] >= lo) & (cards["day_index"] <= hi)]
    cols = [c for c in ("serve_consistency", "kinetic_chain", "forehand_quality", "backhand_quality", "swing_rhythm") if c in d]
    return d.groupby("player_id")[cols].mean()


def weekly_peak_slope(load_history: pd.DataFrame, pid: str, weeks: int = 4) -> float:
    d = load_history[(load_history["player_id"].astype(str) == pid) & (load_history["day_index"] > -7 * weeks)]
    if d.empty:
        return float("nan")
    wk = ((d["day_index"] + 7 * weeks - 1) // 7).astype(int)
    peaks = d.groupby(wk)["max_speed_ms"].max()
    if len(peaks) < 3:
        return float("nan")
    return float(np.polyfit(peaks.index.to_numpy(float), peaks.to_numpy(float), 1)[0])
