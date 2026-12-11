"""CSVSource round-trip, fusion demo, persistence and reports."""
from __future__ import annotations

import numpy as np

from analytics import fusion, pipeline
from core.data_bundle import load_csv_bundle


def test_csv_source_round_trip(bundle, thresholds, scoring, tmp_path):
    bundle.export_csv(tmp_path)
    rb = load_csv_bundle(tmp_path)
    assert rb.validation.ok
    a = pipeline.squad_matches(bundle).sort_values("player_id").reset_index(drop=True)
    b = pipeline.squad_matches(rb).sort_values("player_id").reset_index(drop=True)
    num = a.select_dtypes("number").columns
    assert np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)
    za = pipeline.monitoring(bundle, scoring)[2].sort_values(["player_id", "variable"]).reset_index(drop=True)
    zb = pipeline.monitoring(rb, scoring)[2].sort_values(["player_id", "variable"]).reset_index(drop=True)
    assert np.allclose(za["z"].to_numpy(float), zb["z"].to_numpy(float), equal_nan=True)
    ra = [(r.rule, r.player_id) for r in pipeline.recommendations(bundle, thresholds, scoring)]
    rb_ = [(r.rule, r.player_id) for r in pipeline.recommendations(rb, thresholds, scoring)]
    assert ra == rb_


def test_fusion_demo_recovers_lag_and_improves(bundle):
    res = fusion.run_demo(bundle.fusion_demo)
    assert abs(res["lag_s"] - 0.6) <= 0.15
    r = res["rmse"]
    assert r["video_aligned"] < r["video_unaligned"]
    assert r["fused"] < r["wearable_only"]
    assert r["fused"] <= r["video_aligned"] * 1.05


def test_estimate_lag_synthetic():
    t = np.arange(300.0)
    sp = np.abs(np.sin(t / 7)) + 0.3 * np.abs(np.sin(t / 3.1))
    assert fusion.estimate_lag(sp, np.roll(sp, 3), 8) == 3


def test_persistence_round_trip(bundle, tmp_path):
    from core import persistence as p
    db = tmp_path / "t.db"
    bundle.meta.setdefault("build_seconds", 1.0)
    rid = p.log_run(bundle, db)
    p.log_report("Player report", "P01", bundle.key, "x.pdf", 123, db)
    assert rid == 1
    row = p.read_table("dataset_runs", path=db).iloc[0]
    assert row["scenario"] == "baseline" and row["match_format"] == "best_of_3"
    assert p.read_table("report_history", path=db).iloc[0]["subject"] == "P01"


def test_reports_have_three_sections(bundle, thresholds, scoring):
    from reports.pdf_base import SECTIONS
    from reports.player_report import build_player_report
    from reports.squad_report import build_squad_report
    rp = build_player_report(bundle, "P01", bundle.match_session_id, thresholds, scoring)
    rs = build_squad_report(bundle, bundle.match_session_id, thresholds, scoring)
    for rep in (rp, rs):
        assert list(rep.sections) == list(SECTIONS)
        assert all(rep.sections[s] for s in SECTIONS)
        pdf = rep.to_pdf()
        assert pdf[:4] == b"%PDF" and len(pdf) > 2000
        assert rep.to_csv().decode().startswith("table,")
    assert "match_statistics" in rp.to_csv().decode() and "results" in rs.to_csv().decode()


def test_performance_budget():
    import time
    from core.data_bundle import build_simulated_bundle
    t0 = time.perf_counter()
    b = build_simulated_bundle(11, "baseline")
    assert time.perf_counter() - t0 < 30
    assert b.memory_mb() < 300


def test_bundled_sample_loads_and_is_small():
    from pathlib import Path
    folder = Path(__file__).resolve().parent.parent / "data" / "sample"
    assert sum(p.stat().st_size for p in folder.glob("*.csv")) < 10e6
    b = load_csv_bundle(folder)
    assert b.validation.ok and len(b.players) == 3 and len(b.tracking) > 0
