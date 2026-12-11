"""Determinism, schema, validation and tennis scoring correctness of the simulated dataset."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from conftest import get_bundle
from core.schema import COURT_LENGTH, COURT_WIDTH, END_TYPES, STROKES, TABLE_SPECS
from core.data_bundle import build_simulated_bundle


def test_same_seed_same_hash(bundle):
    again = build_simulated_bundle(42, "baseline")
    assert again.hash() == bundle.hash()


def test_different_seed_differs(bundle):
    assert get_bundle("baseline", 7).hash() != bundle.hash()


def test_validation_passes(bundle):
    rep = bundle.validation
    assert rep.ok, rep.to_frame()[~rep.to_frame()["passed"]]
    assert len(rep.checks) >= 40


def test_schema_columns_and_provenance(bundle):
    for name, spec in TABLE_SPECS.items():
        df = getattr(bundle, name)
        cols = list(spec)
        missing = [c for c in cols if c not in df.columns]
        assert not missing, (name, missing)
        if len(df) and "provenance" in df:
            assert set(df["provenance"].astype(str)) <= {"simulated", "algorithmic_estimate", "video_derived", "measured"}


def test_sizes_are_realistic(bundle):
    assert len(bundle.players) == 8
    assert bundle.matches["session_id"].nunique() == 6
    assert len(bundle.points) > 5000 and len(bundle.strokes) > 50000
    assert set(bundle.strokes["stroke"].astype(str)) <= set(STROKES)
    assert set(bundle.points["end_type"].astype(str)) <= set(END_TYPES)


def _games(score: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", score)]


@pytest.mark.parametrize("fmt,target", [("best_of_3", 6), ("short_sets", 4)])
def test_set_scores_follow_the_rules(fmt, target):
    b = get_bundle("baseline", 42, fmt)
    for r in b.matches.itertuples():
        sets = _games(r.score)
        won = sum(a > c for a, c in sets)
        lost = len(sets) - won
        assert (won, lost) == (r.sets_won, r.sets_lost), r.score
        assert max(won, lost) == 2 and len(sets) in (2, 3), r.score
        for a, c in sets:
            hi, lo = max(a, c), min(a, c)
            # a set ends at target with a 2-game margin, or target+1 after target-1 / target (tiebreak)
            assert (hi == target and hi - lo >= 2) or (hi == target + 1 and lo in (target - 1, target)), (fmt, r.score)
        assert r.won == (won == 2)


def test_points_consistent_with_match(bundle):
    for r in bundle.matches.itertuples():
        p = bundle.points[(bundle.points["session_id"] == r.session_id) & (bundle.points["player_id"] == r.player_id)]
        assert len(p) == r.n_points
        tb = p[p["is_tiebreak"]]
        if len(tb):
            assert "7-6" in r.score or "6-7" in r.score or "5-4" in r.score or "4-5" in r.score


def test_serve_alternates_by_game(bundle):
    """Outside tiebreaks the server is constant within a game and alternates between consecutive games."""
    p = bundle.points[(bundle.points["player_id"] == "P01") & (bundle.points["session_id"] == bundle.match_session_id)]
    p = p[~p["is_tiebreak"]].sort_values("t_start")
    g = p.groupby(["set_no", "game_no"], sort=False)["server"].agg(["nunique", "first"]).reset_index()
    assert (g["nunique"] == 1).all()
    for _, s in g.groupby("set_no"):
        srv = s["first"].tolist()
        assert all(a != b for a, b in zip(srv, srv[1:]))


def test_tracking_inside_bounds_and_plausible(bundle):
    t = bundle.tracking
    assert t["x"].between(-6, COURT_WIDTH + 6).all() and t["y"].between(-8, COURT_LENGTH + 8).all()
    assert t["speed_ms"].max() < 8.0
    assert np.isfinite(t[["x", "y", "speed_ms", "accel_ms2"]].to_numpy(float)).all()


def test_serve_speeds_plausible(bundle):
    s = bundle.points["serve_speed_kmh"].dropna()
    assert 120 < s.median() < 210 and s.max() < 250


def test_rally_length_counts_shots_in_play(bundle):
    p = bundle.points[bundle.points["session_id"] == bundle.match_session_id].head(300)
    s = bundle.shots[bundle.shots["point_id"].isin(p["point_id"]) & (bundle.shots["result"] != "fault")]
    n = s.groupby("point_id", observed=True).size()
    n.index = n.index.astype(str)
    got = p.set_index(p["point_id"].astype(str))["rally_length"]
    assert (n.reindex(got.index).fillna(0).astype(int) == got.astype(int)).all()


def test_export_zip_contains_all_tables(bundle):
    import io
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(bundle.export_zip(("players", "matches"))))
    assert sorted(z.namelist()) == ["matches.csv", "meta.json", "players.csv"]
    assert len(pd.read_csv(z.open("players.csv"))) == 8
