"""Data & Simulation Control: scenario / seed / format / targets, regenerate, reset, export, thresholds,
validation results, dataset browser and run history."""
from __future__ import annotations

import streamlit as st

from core import state
from simulation.scenarios import SCENARIO_DEFAULT_TARGETS, SCENARIO_DESCRIPTIONS, SCENARIOS

FORMAT_LABELS = {"best_of_3": "Best of 3 sets (sets to 6, tiebreak at 6-6)", "short_sets": "Short sets (to 4, tiebreak at 4-4)"}


def dataset_controls(b) -> None:
    c = state.config()
    st.markdown("#### Dataset")
    with st.form("sim_form"):
        c1, c2, c3 = st.columns(3)
        scenario = c1.selectbox("Scenario", SCENARIOS, index=SCENARIOS.index(c["scenario"]))
        seed = c2.number_input("Seed", 0, 2**31 - 1, int(c["seed"]), step=1)
        fmt = c3.selectbox("Match format", state.FORMATS, index=state.FORMATS.index(c["format"]), format_func=FORMAT_LABELS.get)
        targets = st.multiselect("Target players (empty = scenario defaults)", b.player_ids() if c["source"] == "simulated"
                                 else [], default=[t for t in c["targets"] if t in b.player_ids()], format_func=b.player_label)
        source = st.radio("Data source", ["simulated", "sample_csv"], index=["simulated", "sample_csv"].index(c["source"]),
                          horizontal=True, format_func={"simulated": "Simulate (SimulatedSource)",
                                                        "sample_csv": "Bundled sample CSVs (CSVSource)"}.get,
                          disabled=not state.sample_available())
        go = st.form_submit_button("Generate / apply", type="primary")
    st.caption(f"**{scenario}**: {SCENARIO_DESCRIPTIONS.get(scenario, '')} Default targets: "
               f"{', '.join(SCENARIO_DEFAULT_TARGETS.get(scenario, [])) or 'none'}. Generation takes about 10 s.")
    if go:
        state.set_config(scenario=scenario, seed=int(seed), format=fmt, targets=tuple(targets), source=source)
        st.rerun()
    c1, c2, c3 = st.columns(3)
    if c1.button("Reset to defaults", key="dc_reset"):
        st.session_state["config"] = dict(state.DEFAULT_CONFIG)
        st.session_state["threshold_overrides"] = {}
        st.session_state["scoring_overrides"] = {}
        st.rerun()
    if c2.button("Clear caches", key="dc_clear"):
        state.clear_caches()
        st.rerun()
    if c3.button("Prepare export (zip of CSVs)", key="dc_prep"):
        with st.spinner("Writing CSVs..."):
            st.session_state["export_zip"] = (b.key, b.export_zip())
    exp = st.session_state.get("export_zip")
    if exp and exp[0] == b.key:
        c3.download_button(f"Download zip ({len(exp[1]) / 1e6:.1f} MB)", exp[1],
                           f"ti_dataset_seed{b.meta['seed']}_{b.meta['scenario']}.zip", "application/zip", key="dc_zip")
    m = st.columns(5)
    m[0].metric("Players", len(b.players))
    m[1].metric("Points", f"{len(b.points):,}")
    m[2].metric("Strokes (IMU)", f"{len(b.strokes):,}")
    m[3].metric("Bundle memory", f"{b.memory_mb():.0f} MB")
    m[4].metric("Build time", f"{b.meta.get('build_seconds', 0):.1f} s")
    if len(b.scenario_log):
        st.markdown("**Scenario log**")
        st.dataframe(b.scenario_log, hide_index=True, width="stretch")


def threshold_controls() -> None:
    st.markdown("#### Thresholds")
    T, S = state.thresholds(), state.scoring()
    mv, M = T["movement"], S["monitoring"]
    with st.form("thr_form"):
        c = st.columns(4)
        hs = c[0].number_input("High-intensity speed (m/s)", 2.0, 7.0, float(mv["hi_speed_ms"]), 0.1)
        ha = c[1].number_input("High-intensity accel (m/s2)", 1.0, 8.0, float(mv["hi_accel_ms2"]), 0.1)
        md = c[2].number_input("Min duration (s)", 0.1, 2.0, float(mv["min_duration_s"]), 0.1)
        lr = c[3].number_input("Extended rally from shot", 3, 12, int(T["tactical"]["long_rally_min"]))
        c = st.columns(4)
        sm = c[0].number_input("Short rally max (shots)", 1, 8, int(T["rally"]["short_max"]))
        mm = c[1].number_input("Medium rally max (shots)", 3, 15, int(T["rally"]["medium_max"]))
        att = c[2].number_input("Attention z", 0.5, 4.0, float(M["attention_z"]), 0.1)
        rev = c[3].number_input("Review z", 0.5, 5.0, float(M["review_z"]), 0.1)
        if st.form_submit_button("Apply thresholds"):
            if sm >= mm:
                st.error("Short rally max must be below medium rally max.")
            elif att >= rev:
                st.error("Attention z must be below review z.")
            else:
                st.session_state["threshold_overrides"] = {
                    "movement.hi_speed_ms": float(hs), "movement.hi_accel_ms2": float(ha), "movement.min_duration_s": float(md),
                    "tactical.long_rally_min": int(lr), "rally.short_max": int(sm), "rally.medium_max": int(mm)}
                st.session_state["scoring_overrides"] = {"monitoring.attention_z": float(att), "monitoring.review_z": float(rev)}
                st.rerun()
    if st.session_state["threshold_overrides"] or st.session_state["scoring_overrides"]:
        st.caption("Active overrides: " + ", ".join(list(st.session_state["threshold_overrides"]) +
                                                    list(st.session_state["scoring_overrides"])))
        if st.button("Restore config defaults", key="dc_thr_reset"):
            st.session_state["threshold_overrides"] = {}
            st.session_state["scoring_overrides"] = {}
            st.rerun()


def body(b, f):
    t1, t2, t3, t4 = st.tabs(["Simulation", "Thresholds", "Validation & browser", "Run history"])
    with t1:
        dataset_controls(b)
    with t2:
        threshold_controls()
    with t3:
        rep = b.validation
        (st.success if rep.ok else st.error)(f"Validation: {len(rep.checks) - len(rep.failures)} of {len(rep.checks)} checks passed.")
        st.dataframe(rep.to_frame(), hide_index=True, width="stretch")
        name = st.selectbox("Table", list(b.tables()), key="dc_table")
        df = b.tables()[name]
        st.caption(f"{len(df):,} rows x {df.shape[1]} columns; provenance: "
                   f"{', '.join(sorted(map(str, df['provenance'].unique()))) if 'provenance' in df and len(df) else 'n/a'}")
        st.dataframe(df.head(500), width="stretch")
        if st.button(f"Prepare {name}.csv", key="dc_tprep"):
            st.download_button(f"Download {name}.csv", df.to_csv(index=False).encode("utf-8"), f"{name}.csv", "text/csv",
                               key="dc_tcsv")
    with t4:
        try:
            from core.persistence import read_table
            st.markdown("**Generated datasets (data/app.db)**")
            st.dataframe(read_table("dataset_runs"), hide_index=True, width="stretch")
            st.markdown("**Scenario runs**")
            st.dataframe(read_table("scenario_runs"), hide_index=True, width="stretch")
        except Exception as exc:
            st.caption(f"Persistence unavailable: {exc}")


state.page("Data & Simulation Control", body, "Scenario, seed, match format, thresholds, validation and export")
