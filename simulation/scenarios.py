"""Scenario injectors: per-player, per-day modifiers applied inside the generators.

Every player's matches, training and wearable streams use that player's own random streams and their own
opponent, so a modifier on one player never changes another player's data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

DEFAULT_MODS = dict(
    serve_volume=1.0,       # training serve count multiplier
    stroke_volume=1.0,      # training stroke count multiplier
    serve_speed=1.0,        # serve ball / racket speed multiplier
    lag_sd=1.0,             # trunk -> wrist sequencing-lag variability multiplier
    lag_mean_add=0.0,       # ms added to the mean sequencing lag
    serve_cv=1.0,           # serve racket-speed and knee-drive variability multiplier
    shock_cv=1.0,           # groundstroke impact variability multiplier
    sweet_spot_add=0.0,     # shift of the sweet-spot proxy
    swing_cv=1.0,           # swing-time variability multiplier
    bh_long_ue=1.0,         # backhand unforced-error multiplier in extended rallies (>= 5 shots)
    fatigue_k=1.0,          # within-match fatigue accumulation multiplier
    move_speed=1.0,         # maximum court-movement speed multiplier
    hi_moves=1.0,           # training high-intensity movement count multiplier
    thermal_shoulder=0.0,   # degC added to the dominant shoulder post-session response
    rpe_add=0.0,            # added to session RPE
)

SCENARIO_DESCRIPTIONS = {
    "baseline": "No injected change. Normal variation only.",
    "serve_overload": "Serve volume in training roughly doubles over the last 7 days, with a small drop in serve speed "
                      "and a rising dominant-shoulder thermal response.",
    "serve_mechanics_change": "Over 2 weeks the trunk-to-wrist sequencing of the serve becomes more variable, serve speed "
                              "drops and the dominant-shoulder thermal response rises.",
    "backhand_breakdown": "In the last 3 matches backhand unforced errors in extended rallies (5+ shots) more than double.",
    "late_match_fatigue": "In the selected match the player tires much faster: late first-serve percentage, serve speed "
                          "and movement drop, errors rise.",
    "declining_movement": "Over the last 10 days maximum court-movement speed falls about 10 % and high-intensity movements drop about 45 %.",
    "technique_improvement": "After a technical block (last 14 days) serve and groundstroke consistency improve.",
    "combined_demo": "All six injected changes at once, each on its own default player.",
}
SCENARIO_DEFAULT_TARGETS = {
    "baseline": [],
    "serve_overload": ["P03"],
    "serve_mechanics_change": ["P05"],
    "backhand_breakdown": ["P06"],
    "late_match_fatigue": ["P04"],
    "declining_movement": ["P07"],
    "technique_improvement": ["P02"],
}
SCENARIOS = list(SCENARIO_DESCRIPTIONS)
INJECTORS = [k for k in SCENARIO_DEFAULT_TARGETS if k != "baseline"]


def _ramp(day: int, start: int, end: int) -> float:
    return float(np.clip((day - start) / max(end - start, 1), 0.0, 1.0))


def _mods(kind: str, day: int) -> dict:
    m: dict = {}
    if kind == "serve_overload" and day >= -6:
        m.update(serve_volume=2.1, stroke_volume=1.15, rpe_add=1.0)
        if day >= -3:
            r = _ramp(day, -3, 0)
            m.update(serve_speed=1 - 0.03 * r, thermal_shoulder=0.5 * r)
    elif kind == "serve_mechanics_change" and day >= -13:
        r = _ramp(day, -13, 0)
        m.update(lag_sd=1 + 1.6 * r, lag_mean_add=18 * r, serve_speed=1 - 0.07 * r, serve_cv=1 + 0.8 * r,
                 thermal_shoulder=0.95 * r)
    elif kind == "backhand_breakdown" and day >= -14:
        m.update(bh_long_ue=3.4)
    elif kind == "late_match_fatigue" and day == 0:
        m.update(fatigue_k=7.0, rpe_add=1.5)
    elif kind == "declining_movement" and day >= -10:
        r = _ramp(day, -10, 0)
        m.update(move_speed=1 - 0.10 * r, hi_moves=1 - 0.45 * r)
    elif kind == "technique_improvement" and day >= -13:
        r = _ramp(day, -13, -6)
        m.update(serve_cv=1 - 0.45 * r, lag_sd=1 - 0.40 * r, shock_cv=1 - 0.35 * r, swing_cv=1 - 0.35 * r,
                 sweet_spot_add=0.05 * r)
    return m


@dataclass
class ScenarioSpec:
    scenario: str
    assignments: dict[str, list[str]]   # injector kind -> target player ids

    @classmethod
    def build(cls, scenario: str, targets: list[str] | None = None) -> "ScenarioSpec":
        if scenario not in SCENARIO_DESCRIPTIONS:
            raise ValueError(f"unknown scenario {scenario}")
        if scenario == "baseline":
            return cls(scenario, {})
        if scenario == "combined_demo":
            return cls(scenario, {k: list(v) for k, v in SCENARIO_DEFAULT_TARGETS.items() if v})
        return cls(scenario, {scenario: list(targets) if targets else list(SCENARIO_DEFAULT_TARGETS[scenario])})

    def targets(self) -> set[str]:
        return {p for v in self.assignments.values() for p in v}

    def modifiers(self, pid: str, day: int) -> dict:
        out = dict(DEFAULT_MODS)
        for kind, pids in self.assignments.items():
            if pid in pids:
                for k, v in _mods(kind, day).items():
                    out[k] = out[k] + v if k in ("lag_mean_add", "sweet_spot_add", "thermal_shoulder", "rpe_add") else out[k] * v
        return out

    def log_rows(self, reference_date: str) -> list[dict]:
        rows = []
        for kind, pids in self.assignments.items():
            for pid in pids:
                params = {d: _mods(kind, d) for d in (-10, -6, -3, 0) if _mods(kind, d)}
                rows.append({"scenario_id": kind, "player_id": pid, "parameters": json.dumps(params),
                             "applied_at": reference_date, "provenance": "simulated"})
        return rows
