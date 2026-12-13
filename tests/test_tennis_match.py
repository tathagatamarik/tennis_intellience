"""Match Video Lab: court calibration, 3D camera, ball events, points, stats, insights, projects and the page."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tennis_match import analysis as AN
from tennis_match import ball3d as B3
from tennis_match import court as CT
from tennis_match import insights as INS
from tennis_match import jobs
from tennis_match import synthetic as S
from tennis_match.detect import DetectConfig, detect_frames, synthetic_frames

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


@pytest.fixture(scope="module")
def match():
    m = S.simulate(240, seed=5)
    cal = CT.fit(m.marked)
    det = detect_frames(synthetic_frames(m, render=False), S.SyntheticDetector(m), cal, DetectConfig(), m.n_frames)
    r = AN.analyse(det, cal, (m.cam.w, m.cam.h), m.fps, {"A": "Asha", "B": "Bea"})
    return m, cal, det, r


def test_calibration_and_camera(match):
    m, cal, _, _ = match
    assert cal.error_m < 0.1
    assert len(cal.net_points) >= 1
    cam, note = B3.camera_from_calibration(cal, (m.cam.w, m.cam.h))
    assert abs(cam.f - m.cam.f) / m.cam.f < 0.05
    assert np.linalg.norm(cam.C - np.array(m.cam.C)) < 0.5


def test_calibration_rejects_too_few_points():
    m = S.simulate(5, seed=1)
    pts = dict(list({k: v for k, v in m.marked.items() if k not in CT.NET_POINTS}.items())[:3])
    with pytest.raises(ValueError):
        CT.fit(pts)


def test_calibration_json_roundtrip(match):
    _, cal, _, _ = match
    cal2, _ = CT.from_json(CT.to_json(cal, "v.mp4", (1280, 720)))
    assert np.allclose(cal.H, cal2.H)
    assert cal2.net_points == cal.net_points


def test_bounces_are_found_and_placed(match):
    m, _, _, r = match
    tru = m.events[m.events["type"] == "bounce"]
    d = r.events[r.events["type"] == "bounce"]
    found = np.mean([((d["t"] - x).abs() <= 0.1).any() for x in tru["t"]])
    real = np.mean([((tru["t"] - x).abs() <= 0.1).any() for x in d["t"]])
    errs = []
    for x in tru.itertuples():
        j = (d["t"] - x.t).abs()
        if len(j) and j.min() <= 0.1:
            k = j.idxmin()
            errs.append(np.hypot(d.loc[k, "x"] - x.X, d.loc[k, "y"] - x.Y))
    assert found > 0.5
    assert real > 0.85
    assert np.median(errs) < 0.4


def test_points_are_segmented(match):
    m, _, _, r = match
    assert abs(len(r.points) - len(m.points)) <= max(2, 0.15 * len(m.points))
    assert set(r.points["server"].dropna()) <= {"Asha", "Bea"}


def test_stats_and_insights(match):
    _, _, _, r = match
    assert list(r.stats.index) == ["Asha", "Bea"] or set(r.stats.index) == {"Asha", "Bea"}
    s = r.stats
    assert (s["points won"].sum() <= len(r.points))
    for c in ("1st serve in %", "deep %", "cross %", "distance (m)"):
        assert c in s.columns
    v = s["1st serve in %"].dropna()
    assert ((v >= 0) & (v <= 100)).all()
    assert 0 <= r.quality["ball_seen_pct"] <= 100
    df = INS.to_frame(r.insights)
    assert {"player", "area", "title", "saw", "means", "try_this", "confidence"} <= set(df.columns) or df.empty


def test_insight_rules_fire_on_clear_patterns():
    stats = pd.DataFrame({"points won": [5], "points decided": [20], "points served": [10], "1st serve in %": [40.0],
                          "2nd serve in %": [70.0], "double faults": [4], "2nd serve points won %": [30.0],
                          "errors": [10], "balls not returned by the opponent": [2], "rally shots seen": [40],
                          "short %": [50.0], "deep %": [40.0], "cross %": [80.0], "line %": [10.0], "middle %": [10.0],
                          "serve T %": [20.0], "serve body %": [10.0], "serve wide %": [70.0],
                          "contact behind baseline (m)": [3.0],
                          "distance from the middle when the opponent hits (m)": [2.0]}, index=["Asha"])
    out = INS.build(stats, pd.DataFrame(), pd.DataFrame(), {"ball_seen_pct": 90.0, "inferred_shots_pct": 5.0,
                                                            "unclear_points_pct": 5.0, "close_calls": 0}, 10.0)
    areas = " ".join(i.title for i in out).lower()
    assert "first serve" in areas or "1st serve" in areas
    assert len(out) >= 4
    for i in out:
        assert i.saw and i.means and i.try_this


def test_point_edits_override_winner(match):
    _, _, _, r = match
    k = int(r.points["point"].iloc[0])
    other = "Bea" if r.points["winner"].iloc[0] == "Asha" else "Asha"
    p = AN.apply_point_edits(r.points, pd.DataFrame({"point": [k], "winner": [other], "how": ["error"]}))
    assert p.loc[p["point"] == k, "winner"].iloc[0] == other
    assert p.loc[p["point"] == k, "confidence"].iloc[0] == "coach"


def test_project_save_and_load(tmp_path, match):
    _, cal, det, _ = match
    p = jobs.save_project(tmp_path, "Final 1", cal, det.assign(part="Part 1"), {"name": "Final 1", "fps": 25,
                                                                                 "frame_size": [1280, 720]})
    jobs.save_edits(p, pd.DataFrame({"point": [1], "winner": ["Asha"], "how": ["error"]}), {"A": "Asha", "B": "Bea"})
    pr = jobs.load_project(p)
    assert len(pr["det"]) == len(det)
    assert pr["meta"]["names"]["A"] == "Asha"
    assert len(pr["edits"]) == 1
    assert jobs.list_projects(tmp_path) == [p]


def test_disclaimer_is_honest():
    t = AN.DISCLAIMER.lower()
    assert "synthetic" in t and "consent" in t and "not modelled" in t


def test_page_demo_flow():
    at = AppTest.from_file(APP, default_timeout=600)
    at.switch_page("dashboard/14_match_video_lab.py")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "Match Video Lab"
    fit = [b for b in at.button if b.key == "mv_fit"][0]
    fit.click().run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.key == "mv_run"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    labels = {m.label for m in at.metric}
    assert {"Points won", "1st serve in", "Bounces found"} <= labels
    text = " ".join(md.value for md in at.markdown)
    assert "What we saw" in text or "No clear patterns" in " ".join(i.value for i in at.info)
