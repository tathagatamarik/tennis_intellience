"""Each scenario triggers its intended rule for its target, moves the underlying metric in the expected direction,
leaves non-target players unchanged, and the baseline stays clean."""
from __future__ import annotations

import pandas as pd
import pytest

from analytics import match_stats, pipeline, tactical_engine
from conftest import get_bundle
from simulation.scenarios import INJECTORS, SCENARIO_DEFAULT_TARGETS

EXPECTED_RULE = {
    "serve_overload": "R1_serve_volume",
    "serve_mechanics_change": "R2_serve_mechanics",
    "backhand_breakdown": "R4_backhand_extended_rallies",
    "late_match_fatigue": "R5_late_match_decline",
    "declining_movement": "R6_movement_decline",
    "technique_improvement": "R7_technique_improvement",
}


def _recs(b, thresholds, scoring):
    return {(r.rule, r.player_id) for r in pipeline.recommendations(b, thresholds, scoring)}


def _z(b, scoring, pid, var):
    _, _, z = pipeline.monitoring(b, scoring)
    return z[(z["player_id"] == pid) & (z["variable"] == var)].iloc[0]


def test_baseline_is_clean(thresholds, scoring):
    b = get_bundle("baseline")
    assert _recs(b, thresholds, scoring) == set()
    status, _, _ = pipeline.monitoring(b, scoring)
    # natural variation is allowed (a long three-set match lifts 7-day load), but the board must stay mostly normal
    assert (status["status"] == "Sports-science review recommended").sum() <= 1
    assert (status["status"] == "Normal monitoring").sum() >= 6


@pytest.mark.parametrize("scenario", sorted(EXPECTED_RULE))
def test_scenario_triggers_rule_for_target(scenario, thresholds, scoring):
    pid = SCENARIO_DEFAULT_TARGETS[scenario][0]
    assert (EXPECTED_RULE[scenario], pid) in _recs(get_bundle(scenario), thresholds, scoring)


def test_combined_demo_triggers_every_rule(thresholds, scoring):
    got = {r for r, _ in _recs(get_bundle("combined_demo"), thresholds, scoring)}
    assert set(EXPECTED_RULE.values()) | {"R3_shoulder_thermal_observation"} <= got


@pytest.mark.parametrize("scenario", sorted(EXPECTED_RULE))
def test_target_direction(scenario, thresholds, scoring):
    base, sc = get_bundle("baseline"), get_bundle(scenario)
    pid = SCENARIO_DEFAULT_TARGETS[scenario][0]
    if scenario == "serve_overload":
        assert _z(sc, scoring, pid, "serves_7d")["current"] > 1.4 * _z(base, scoring, pid, "serves_7d")["current"]
    elif scenario == "serve_mechanics_change":
        assert _z(sc, scoring, pid, "serve_lag_cv")["z"] > _z(base, scoring, pid, "serve_lag_cv")["z"] + 2
        assert _z(sc, scoring, pid, "serve_speed")["current"] < _z(base, scoring, pid, "serve_speed")["current"]
    elif scenario == "backhand_breakdown":
        def rate(b):
            ms = sorted(b.matches["session_id"].astype(str).unique())[-3:]
            p = b.points[(b.points["player_id"] == pid) & b.points["session_id"].astype(str).isin(ms)]
            s = b.shots[(b.shots["player_id"] == pid) & b.shots["session_id"].astype(str).isin(ms)]
            return tactical_engine.backhand_under_rally(p, s, thresholds["tactical"]["long_rally_min"])["rate_long"]
        assert rate(sc) > 1.4 * rate(base)
    elif scenario == "late_match_fatigue":
        def drop(b):
            th = match_stats.thirds(match_stats.match_points(b.points, b.match_session_id, pid))
            return th.iloc[0]["Avg 1st serve km/h"] - th.iloc[2]["Avg 1st serve km/h"]
        assert drop(sc) > drop(base) + 5
    elif scenario == "declining_movement":
        assert _z(sc, scoring, pid, "peak_speed_7d")["z"] < _z(base, scoring, pid, "peak_speed_7d")["z"] - 1
    elif scenario == "technique_improvement":
        cards = pipeline.scorecards(sc, scoring)
        base_cards = pipeline.scorecards(base, scoring)

        def gain(c):
            d = c[c["player_id"] == pid]
            return d[d["day_index"] >= -6]["serve_consistency"].mean() - d[d["day_index"] <= -15]["serve_consistency"].mean()
        assert gain(cards) > gain(base_cards) + 8


def _rows(df: pd.DataFrame, pids: set[str]) -> pd.DataFrame:
    from core.data_bundle import _plain
    d = _plain(df)
    return d[d["player_id"].astype(str).isin(pids)].reset_index(drop=True)


@pytest.mark.parametrize("scenario", INJECTORS)
def test_non_targets_unchanged(scenario):
    base, sc = get_bundle("baseline"), get_bundle(scenario)
    others = set(base.player_ids()) - set(SCENARIO_DEFAULT_TARGETS[scenario])
    for name in ("matches", "points", "shots", "tracking", "strokes", "thermal", "load_history"):
        pd.testing.assert_frame_equal(_rows(getattr(base, name), others), _rows(getattr(sc, name), others),
                                      obj=f"{scenario}:{name}")


def test_scenario_log_records_targets():
    sc = get_bundle("serve_overload")
    assert len(sc.scenario_log) > 0
    assert set(sc.scenario_log["player_id"].astype(str)) == {"P03"}
