"""Page smoke tests with streamlit.testing.v1.AppTest: every page under the default seed and several scenarios."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
PAGES = {
    "01_executive_dashboard.py": ("Executive Dashboard", ["Matches won", "Squad 1st serve in"]),
    "02_match_analytics.py": ("Match Analytics", ["Points won", "1st serve in"]),
    "03_player_intelligence.py": ("Player Intelligence", ["Typical serve speed", "Distance"]),
    "04_stroke_biomechanics.py": ("Stroke & Biomechanics", ["Strokes detected"]),
    "05_load_fatigue_monitoring.py": ("Load & Fatigue Monitoring", []),
    "06_thermal_intelligence.py": ("Thermal Intelligence", []),
    "07_tactical_analytics.py": ("Tactical Analytics", []),
    "08_computer_vision_lab.py": ("Computer Vision Lab", ["ultralytics", "OpenCV"]),
    "09_recommendations.py": ("Recommendations", []),
    "10_reports.py": ("Reports", []),
    "11_data_simulation_control.py": ("Data & Simulation Control", ["Players", "Points"]),
}
SCENARIOS = ["baseline", "combined_demo", "short_sets"]


def _run(page: str, scenario: str, player: str | None = None) -> AppTest:
    fmt = "short_sets" if scenario == "short_sets" else "best_of_3"
    scen = "baseline" if scenario == "short_sets" else scenario
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["config"] = {"seed": 42, "scenario": scen, "format": fmt, "targets": (), "source": "simulated"}
    if player:
        at.session_state["f_player"] = player
    at.switch_page(f"dashboard/{page}")
    at.run()
    return at


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("page", list(PAGES))
def test_page_renders(page, scenario):
    at = _run(page, scenario)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    title, metrics = PAGES[page]
    assert at.title and at.title[0].value == title
    labels = {m.label for m in at.metric}
    for m in metrics:
        assert m in labels, (m, labels)
    banner = " ".join(md.value for md in at.markdown)
    assert "Prototype" in banner


@pytest.mark.parametrize("player", ["P04", "P08"])
@pytest.mark.parametrize("page", ["02_match_analytics.py", "04_stroke_biomechanics.py", "07_tactical_analytics.py"])
def test_pages_for_other_players(page, player):
    at = _run(page, "baseline", player)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_recommendations_page_lists_combined_rules():
    at = _run("09_recommendations.py", "combined_demo")
    n = [m.value for m in at.metric if m.label == "Recommendations"][0]
    assert int(n) >= 6


@pytest.mark.parametrize("page", ["01_executive_dashboard.py", "03_player_intelligence.py", "05_load_fatigue_monitoring.py"])
def test_pages_on_bundled_sample(page):
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["config"] = {"seed": 42, "scenario": "baseline", "format": "best_of_3", "targets": (),
                                  "source": "sample_csv"}
    at.switch_page(f"dashboard/{page}")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
