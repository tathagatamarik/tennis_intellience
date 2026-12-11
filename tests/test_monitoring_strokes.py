"""Monitoring rules, stroke scorecards, IMU window features and movement helpers on known inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics import monitoring as mon, stroke_engine as se
from simulation.strokes import features_from_window
from utils.helpers import piecewise_score
from utils.movement import high_intensity_moves, kinematics, runs


def test_piecewise_score_both_directions():
    assert piecewise_score(0.035, 0.035, 0.11) == 100 and piecewise_score(0.11, 0.035, 0.11) == 0
    assert np.isclose(piecewise_score(0.0725, 0.035, 0.11), 50)
    assert piecewise_score(0.86, 0.86, 0.62) == 100 and piecewise_score(0.5, 0.86, 0.62) == 0
    assert np.isnan(piecewise_score(np.nan, 0.86, 0.62))


def test_classify_rules():
    rules = {"attention_z": 1.5, "review_z": 2.0, "review_min_variables": 2, "trend_sessions": 5}
    assert mon.classify({"a": 0.3, "b": -2.0}, [], rules)[0] == "Normal monitoring"
    assert mon.classify({"a": 1.6}, [], rules)[0] == "Attention required"
    assert mon.classify({"a": 2.1}, [], rules)[0] == "Sports-science review recommended"
    assert mon.classify({"a": 1.6, "b": 1.7}, [], rules)[0] == "Sports-science review recommended"
    assert mon.classify({"a": 0.1}, ["a"], rules)[0] == "Attention required"
    assert mon.classify({"a": np.nan}, [], rules)[0] == "Normal monitoring"


def _daily(values: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"day_index": list(values), "v": list(values.values())})


def test_load_deviation_uses_rolling_sums_and_sd_floor():
    # constant 100 per day: 7-day sums are 700 everywhere, SD 0 -> floor 0.2 * 700 = 140
    d = {k: 100.0 for k in range(-41, 1)}
    d.update({k: 200.0 for k in range(-6, 1)})  # last 7 days double
    r = mon.deviation(_daily(d), "v", "load", "up", 0.2)
    assert r["current"] == 1400 and r["mean"] == 700 and np.isclose(r["sd"], 140) and np.isclose(r["z"], 5.0)


def test_session_deviation_direction():
    d = {k: 10.0 + (k % 2) for k in range(-41, 1)}
    d.update({k: 6.0 for k in range(-6, 1)})
    up = mon.deviation(_daily(d), "v", "strokes", "up", 0.05)
    down = mon.deviation(_daily(d), "v", "strokes", "down", 0.05)
    assert up["z"] < -3 and np.isclose(up["dz"], up["z"]) and np.isclose(down["dz"], -down["z"])


def test_monotonic_trend():
    df = pd.DataFrame({"day_index": range(-10, 0), "v": [1, 1, 1, 1, 1, 1.0, 1.5, 2.0, 2.5, 3.0]})
    assert mon.monotonic_trend(df, "v", "up", 5, 1.0, 0.5)
    assert not mon.monotonic_trend(df, "v", "down", 5, 1.0, 0.5)
    assert not mon.monotonic_trend(df, "v", "up", 5, 1.0, 5.0)


def test_scorecards_range_and_columns(bundle, scoring):
    cards = se.scorecards(bundle.strokes, bundle.sessions, scoring)
    dims = list(se.dimensions(scoring))
    assert set(dims) <= set(cards.columns)
    vals = cards[dims].to_numpy(float)
    assert np.nanmin(vals) >= 0 and np.nanmax(vals) <= 100
    assert cards.groupby("player_id").size().min() >= 20


def test_session_aggregates_match_manual(bundle, scoring):
    st = bundle.strokes[(bundle.strokes["player_id"] == "P03") & (bundle.strokes["session_id"] == bundle.match_session_id)]
    agg = se.session_aggregates(st, scoring["scorecards"]["ideal_serve_lag_ms"]).iloc[0]
    sv = st[st["stroke"] == "serve"]["racket_speed_kmh"]
    assert np.isclose(agg["serve_racket_mean"], sv.mean())
    assert np.isclose(agg["serve_racket_cv"], sv.std(ddof=1) / sv.mean())
    assert agg["n_strokes"] == len(st)


def test_imu_windows_reproduce_features(bundle):
    w = bundle.imu_windows
    ids = w["stroke_id"].astype(str).unique()[:12]
    feats = bundle.strokes.set_index(bundle.strokes["stroke_id"].astype(str))
    for sid in ids:
        g = w[w["stroke_id"].astype(str) == sid].sort_values("sample")
        f = features_from_window({c: g[c].to_numpy(float) for c in ("ax", "ay", "az", "gx", "gy", "gz")})
        row = feats.loc[sid]
        assert np.isclose(f["wrist_angvel_dps"], row["wrist_angvel_dps"], rtol=1e-3)
        assert np.isclose(f["pronation_dps"], row["pronation_dps"], rtol=1e-3)
        assert np.isclose(f["impact_shock_g"], row["impact_shock_g"], rtol=1e-3)
        assert len(g) == 161 and np.isclose(g["t_rel"].iloc[0], -0.4)


def test_kinematics_and_runs():
    hz = 10.0
    t = np.arange(0, 3, 1 / hz)
    x = 2.0 * t  # 2 m/s straight line
    sp, acc, step = kinematics(x, np.zeros_like(x), hz)
    assert np.allclose(sp, 2.0, atol=1e-6) and np.allclose(acc, 0, atol=1e-6)
    m = np.zeros(30, bool)
    m[3:8] = True
    m[10:12] = True
    assert runs(m, hz, 0.3, 0.4) == [(3, 12)]
    assert runs(m, hz, 0.3, 0.1) == [(3, 8)]
    s = np.where(m, 4.5, 1.0)
    assert high_intensity_moves(s, np.zeros(30), hz, 4.0, 3.0, 0.3, 0.1) == 1


def test_acute_chronic_shape(bundle):
    ac = mon.acute_chronic(bundle.load_history, "P01")
    assert len(ac) == 42 and ac["acute_7d"].isna().sum() == 6 and ac["chronic_28d"].isna().sum() == 27


@pytest.mark.parametrize("pid", ["P01", "P05"])
def test_monitoring_board_has_all_variables(bundle, scoring, pid):
    from analytics.pipeline import monitoring
    status, flags, z = monitoring(bundle, scoring)
    assert len(status) == 8
    assert set(z[z["player_id"] == pid]["variable"]) == set(scoring["monitoring"]["variables"])
    assert all(e["plain_language_text"].endswith("not a medical finding.") for e in flags[pid])
