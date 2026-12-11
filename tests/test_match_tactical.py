"""Match statistics and tactical engines cross-checked against the raw point / shot tables."""
from __future__ import annotations

import numpy as np

from analytics import match_stats as ms, movement_engine as me, tactical_engine as te


def _p(bundle, pid="P01"):
    return ms.match_points(bundle.points, bundle.match_session_id, pid)


def _s(bundle, pid="P01"):
    return ms.match_shots(bundle.shots, bundle.match_session_id, pid)


def test_serve_return_hand_check(bundle):
    p = _p(bundle)
    d = ms.serve_return(p, "player")
    sv = p[p["server"] == "player"]
    assert d["Points won"] == (p["winner"] == "player").sum()
    assert d["Aces"] == ((p["end_type"] == "ace") & (p["end_by"] == "player")).sum()
    assert np.isclose(d["1st serve in %"], 100 * sv["first_serve_in"].mean())
    o = ms.serve_return(p, "opponent")
    assert d["Points won"] + o["Points won"] == len(p)
    assert np.isclose(d["Return points won %"] + o["Service points won %"], 100)


def test_match_score_consistent_with_points(bundle):
    for pid in bundle.player_ids():
        m = bundle.matches[(bundle.matches["session_id"] == bundle.match_session_id) & (bundle.matches["player_id"] == pid)].iloc[0]
        p = _p(bundle, pid)
        assert len(p) == m["n_points"]
        assert p["set_no"].max() == m["sets_won"] + m["sets_lost"]


def test_rally_buckets_and_momentum(bundle, thresholds):
    p = _p(bundle)
    rb = ms.rally_buckets(p, thresholds["rally"]["short_max"], thresholds["rally"]["medium_max"])
    assert rb["points"].sum() == len(p) and rb["won"].sum() == (p["winner"] == "player").sum()
    mo = ms.momentum(p)
    won = (p["winner"] == "player").sum()
    assert mo["diff"].iloc[-1] == won - (len(p) - won)


def test_thirds_cover_match(bundle):
    p = _p(bundle)
    th = ms.thirds(p)
    assert th["points"].sum() == len(p) and len(th) == 3


def test_serve_placement_shares(bundle):
    sp = te.serve_placement(_p(bundle))
    for _, g in sp.groupby("serve_side"):
        assert np.isclose(g["share_pct"].sum(), 100)
    assert set(sp["serve_target"]) <= {"wide", "body", "T"}


def test_serve_landings_in_service_boxes(bundle):
    from core.schema import CENTER_X, FAR_SERVICE_Y, NET_Y, SINGLES_X0, SINGLES_X1
    s = _s(bundle)
    lands = te.serve_landings(s, "player")
    ok = lands[lands["result"].isin(["in", "winner"])]
    assert ok["land_y"].between(NET_Y - 0.05, FAR_SERVICE_Y + 0.05).all()
    assert ok["land_x"].between(SINGLES_X0 - 0.05, SINGLES_X1 + 0.05).all()
    assert abs(ok["land_x"].mean() - CENTER_X) < 1.5


def test_shot_direction_and_plus_one(bundle):
    p, s = _p(bundle), _s(bundle)
    sd = te.shot_direction(s)
    for _, g in sd.groupby("stroke"):
        assert np.isclose(g["share_pct"].sum(), 100)
    po = te.serve_plus_one(p, s)
    assert np.isclose(po["share_pct"].sum(), 100) and po["won_pct"].between(0, 100).all()


def test_backhand_under_rally_counts(bundle):
    p, s = _p(bundle), _s(bundle)
    r = te.backhand_under_rally(p, s, 5)
    bh = s[(s["hitter"] == "player") & (s["stroke"] == "backhand")]
    assert r["bh_long"] + r["bh_short"] == len(bh)
    n_ue = ((p["end_type"] == "unforced_error") & (p["end_by"] == "player") & (p["end_stroke"] == "backhand")).sum()
    assert r["ue_long"] + r["ue_short"] == n_ue


def test_pressure_table(bundle):
    pt = te.pressure_table(_p(bundle))
    assert pt.iloc[0]["points"] + pt.iloc[1]["points"] == len(_p(bundle))


def test_movement_summary_matches_raw(bundle, thresholds):
    tr = me.match_tracking(bundle.tracking, bundle.match_session_id, "P02")
    sm = me.movement_summary(tr, thresholds, 10.0)
    assert np.isclose(sm["Distance (m)"], tr["dist_m"].sum())
    assert np.isclose(sm["Max speed (m/s)"], tr["speed_ms"].max())
    zones = sum(v for k, v in sm.items() if k.startswith("Zone"))
    assert np.isclose(zones, sm["Distance (m)"], rtol=1e-6)
    h, xe, ye = me.heatmap(tr)
    assert np.isclose(h.sum(), 100, atol=0.5)


def test_insights_are_strings(bundle, thresholds):
    ins = te.insights(_p(bundle), _s(bundle), "R", thresholds)
    assert all(isinstance(i, str) and i for i in ins)
