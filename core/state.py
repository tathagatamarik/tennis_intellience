"""Session-state helpers: dataset configuration, persistent sidebar filters, cached bundle and analytics.

The bundle is cached with st.cache_resource (one shared object per configuration, never copied); heavy analytics are
cached with st.cache_data keyed by (bundle key, thresholds key) with the unhashable objects passed as _-prefixed args.
"""
from __future__ import annotations

import copy
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from config.settings import DATA_DIR, MATCH_FORMATS, SETTINGS, load_scoring, load_thresholds, thresholds_key
from core.data_bundle import DataBundle, build_simulated_bundle, load_csv_bundle
from simulation.scenarios import SCENARIOS

SAMPLE_DIR = DATA_DIR / "sample"
BANNER = "Prototype — simulated sensor data"
SET_CHOICES = ["All", "Set 1", "Set 2", "Set 3"]
FORMATS = list(MATCH_FORMATS)

DEFAULT_CONFIG = {"seed": SETTINGS.simulation.default_seed, "scenario": "baseline",
                  "format": SETTINGS.simulation.default_format, "targets": (), "source": "simulated"}


# ---------------------------------------------------------------------------------------------
# configuration in session state
# ---------------------------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("config", dict(DEFAULT_CONFIG))
    ss.setdefault("threshold_overrides", {})
    ss.setdefault("scoring_overrides", {})


def config() -> dict:
    init_state()
    return st.session_state["config"]


def set_config(**kw) -> None:
    init_state()
    cfg = dict(st.session_state["config"])
    cfg.update(kw)
    if "targets" in cfg:
        cfg["targets"] = tuple(cfg["targets"] or ())
    st.session_state["config"] = cfg
    for k in ("f_player", "f_match", "f_sensor_session"):
        st.session_state.pop(k, None)


def _apply_overrides(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for path, value in overrides.items():
        node = out
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return out


def thresholds() -> dict:
    init_state()
    return _apply_overrides(load_thresholds(), st.session_state["threshold_overrides"])


def scoring() -> dict:
    init_state()
    return _apply_overrides(load_scoring(), st.session_state["scoring_overrides"])


# ---------------------------------------------------------------------------------------------
# cached bundle and analytics
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Generating simulated dataset...", max_entries=3)
def _cached_bundle(source: str, seed: int, scenario: str, fmt: str, targets: tuple) -> DataBundle:
    t0 = time.perf_counter()
    if source == "sample_csv" and (SAMPLE_DIR / "players.csv").exists():
        b = load_csv_bundle(SAMPLE_DIR)
    else:
        b = build_simulated_bundle(seed, scenario, fmt, list(targets) or None)
    b.meta["build_seconds"] = round(time.perf_counter() - t0, 2)
    b.meta["source"] = source
    try:
        from core.persistence import log_run
        log_run(b)
    except Exception:  # persistence is best-effort; never block the UI
        pass
    return b


def bundle() -> DataBundle:
    c = config()
    return _cached_bundle(c["source"], int(c["seed"]), c["scenario"], c["format"], tuple(c["targets"]))


def _key(*dicts: dict) -> str:
    return "|".join(thresholds_key(d) for d in dicts)


@st.cache_data(show_spinner=False, max_entries=8)
def _monitoring(_b: DataBundle, bkey: str, skey: str, _S: dict):
    from analytics.pipeline import monitoring as mon
    return mon(_b, _S)


def monitoring():
    b, S = bundle(), scoring()
    return _monitoring(b, b.key, _key(S), S)


@st.cache_data(show_spinner=False, max_entries=8)
def _daily(_b: DataBundle, bkey: str, skey: str, _S: dict) -> pd.DataFrame:
    from analytics.pipeline import daily
    return daily(_b, _S)


def daily() -> pd.DataFrame:
    b, S = bundle(), scoring()
    return _daily(b, b.key, _key(S), S)


@st.cache_data(show_spinner=False, max_entries=8)
def _scorecards(_b: DataBundle, bkey: str, skey: str, _S: dict) -> pd.DataFrame:
    from analytics.pipeline import scorecards as sc
    return sc(_b, _S)


def scorecards() -> pd.DataFrame:
    b, S = bundle(), scoring()
    return _scorecards(b, b.key, _key(S), S)


@st.cache_data(show_spinner=False, max_entries=16)
def _squad_matches(_b: DataBundle, bkey: str, session_id: str) -> pd.DataFrame:
    from analytics.pipeline import squad_matches
    return squad_matches(_b, session_id)


def squad_matches(session_id: str | None = None) -> pd.DataFrame:
    b = bundle()
    return _squad_matches(b, b.key, session_id or b.match_session_id)


@st.cache_data(show_spinner=False, max_entries=8)
def _movement(_b: DataBundle, bkey: str, tkey: str, _T: dict) -> pd.DataFrame:
    from analytics.movement_engine import squad_movement
    return squad_movement(_b.tracking, _b.match_session_id, _b.player_ids(), _T, float(_b.meta.get("tracking_hz", 10)))


def movement() -> pd.DataFrame:
    b, T = bundle(), thresholds()
    return _movement(b, b.key, _key(T), T)


@st.cache_data(show_spinner=False, max_entries=8)
def _recommendations(_b: DataBundle, bkey: str, key: str, _T: dict, _S: dict) -> list:
    from analytics.pipeline import recommendations as rec
    return rec(_b, _T, _S)


def recommendations() -> list:
    b, T, S = bundle(), thresholds(), scoring()
    return _recommendations(b, b.key, _key(T, S), T, S)


def clear_caches() -> None:
    _cached_bundle.clear()
    for f in (_monitoring, _daily, _scorecards, _squad_matches, _movement, _recommendations):
        f.clear()


# ---------------------------------------------------------------------------------------------
# persistent sidebar filters
# ---------------------------------------------------------------------------------------------
@dataclass
class Filters:
    player_id: str
    match_id: str
    sensor_session_id: str
    set_choice: str

    def set_no(self) -> int | None:
        return None if self.set_choice == "All" else int(self.set_choice.split()[-1])


def sidebar() -> Filters:
    """Render the persistent sidebar filters and return the current selection."""
    init_state()
    b = bundle()
    c = config()
    ss = st.session_state
    with st.sidebar:
        st.markdown("### Filters")
        pids = b.player_ids()
        if ss.get("f_player") not in pids:
            ss["f_player"] = pids[0]
        player_id = st.selectbox("Player", pids, key="f_player", format_func=b.player_label)
        ms = b.matches[b.matches["player_id"].astype(str) == player_id].sort_values("session_id", ascending=False)
        mids = ms["session_id"].astype(str).tolist()
        mlabel = {str(r.session_id): f"{r.session_id} · {r.surface} · {'W' if r.won else 'L'} {r.score}" for r in ms.itertuples()}
        if ss.get("f_match") not in mids:
            ss["f_match"] = b.match_session_id if b.match_session_id in mids else mids[0]
        match_id = st.selectbox("Match", mids, key="f_match", format_func=lambda s: mlabel.get(s, s))
        full = b.sessions[b.sessions["has_full_res"]].sort_values("day_index", ascending=False)
        slabel = {str(r.session_id): f"{r.session_id} · {r.type} · {r.label} · {r.date}" for r in full.itertuples()}
        sids = full["session_id"].astype(str).tolist()
        if ss.get("f_sensor_session") not in sids:
            ss["f_sensor_session"] = sids[0]
        sensor = st.selectbox("Sensor session (full-resolution)", sids, key="f_sensor_session", format_func=lambda s: slabel.get(s, s))
        set_choice = st.radio("Set", SET_CHOICES, key="f_set", horizontal=True)
        st.divider()
        st.markdown("### Active dataset")
        st.caption(f"Scenario: **{c['scenario']}**  \nSeed: **{c['seed']}**  \nMatch format: **{c['format']}**"
                   f"  \nSource: **{c['source']}**")
        st.page_link("dashboard/11_data_simulation_control.py", label="Change in Data & Simulation Control")
    return Filters(player_id=player_id, match_id=match_id, sensor_session_id=sensor, set_choice=set_choice)


def banner() -> None:
    c = config()
    st.markdown(
        f"<div class='fi-banner'><b>{BANNER}</b> &nbsp;|&nbsp; seed {c['seed']} &nbsp;|&nbsp; scenario "
        f"<b>{c['scenario']}</b> &nbsp;|&nbsp; format {c['format']}</div>", unsafe_allow_html=True)


def provenance(*kinds: str, note: str = "") -> None:
    """Provenance caption shown under every metric block."""
    names = {"simulated": "Simulated", "algorithmic_estimate": "Algorithmic estimate", "video_derived": "Video-derived",
             "measured": "Measured"}
    badges = " ".join(f"<span class='fi-badge fi-{k}'>{names.get(k, k)}</span>" for k in kinds)
    st.markdown(f"<div class='fi-prov'>Provenance: {badges} {note}</div>", unsafe_allow_html=True)


def page(title: str, body: Callable[[DataBundle, Filters], None], subtitle: str = "") -> None:
    """Page boundary: header, banner, filters, and error capture (st.error, never a raw traceback)."""
    try:
        b = bundle()
        f = sidebar()
    except Exception as exc:  # dataset build failed
        st.title(title)
        st.error(f"The dataset could not be built: {exc}. Open Data & Simulation Control to reset the configuration.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    banner()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    try:
        body(b, f)
    except Exception as exc:
        st.error(f"This page hit an error while rendering ({type(exc).__name__}: {exc}). "
                 "Other pages are unaffected; try another filter or reset the dataset.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


def set_filter(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    n = f.set_no()
    if n is None or "set_no" not in df.columns:
        return df
    return df[df["set_no"] == n]


def sample_available() -> bool:
    return (SAMPLE_DIR / "players.csv").exists()


def root() -> Path:
    return Path(__file__).resolve().parent.parent
