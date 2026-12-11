# Architecture

```
app.py                      st.navigation with 11 st.Page entries; global CSS; theme registration
dashboard/                  one file per page; each calls core.state.page(title, body)
core/
  schema.py                 court constants (ITF), enums, table specs (columns + kinds)
  sources.py                DataSource ABC; SimulatedSource (lazy simulator import); CSVSource
  data_bundle.py            DataBundle (all tables + validation report + meta), export, build_* helpers
  state.py                  session config, threshold overrides, cached bundle / analytics, sidebar filters
  persistence.py            SQLite run / scenario / report history (data/app.db, best-effort)
config/                     settings.py (dataclasses + YAML loaders), thresholds.yaml, scoring.yaml
simulation/                 rng (per-label child streams), players, scenarios, match_engine, strokes, thermal, generate
analytics/                  match_stats, movement_engine, stroke_engine, monitoring, thermal_engine, tactical_engine,
                            fusion, recommendation_engine, pipeline (bundle-level entry points)
visualizations/             theme (single Plotly template), court, charts, thermal_charts
computer_vision/            model_loader, video_io, player_detection, player_tracking, player_roles, ball_detection,
                            court_mapping, pipeline
reports/                    pdf_base (fpdf2), report_model, player_report, squad_report
utils/                      helpers, movement (kinematics and run detection shared by simulator and analytics),
                            data_validation
tools/make_sample_data.py   writes the trimmed bundled sample (data/sample/)
tests/                      pytest suite including AppTest page smoke tests
```

## Data flow

1. `core.state.bundle()` builds a `DataBundle` from a `DataSource` and caches it with `st.cache_resource` (keyed by source, seed, scenario, format, targets).
2. `build_bundle` reads every table, validates it (`utils.data_validation`), and converts high-cardinality string columns to categoricals to reduce memory (about 70 MB for the default bundle).
3. Analytics functions are pure (`DataFrame in, DataFrame out`). `core.state` caches the expensive ones with `st.cache_data`, keyed by the bundle key plus a hash of the active thresholds; bundles and config dicts are passed as `_`-prefixed (unhashed) arguments.
4. Pages read cached results, render Plotly charts and tables, and show a provenance caption under each metric block.

## Layer rules (tested)

- `analytics`, `computer_vision`, `visualizations` and `reports` never import `simulation`.
- `core.sources` imports the simulator lazily, so a CSV or device deployment never loads it.
- Pages do not compute metrics themselves beyond light filtering; definitions live in analytics.

## Determinism

`simulation.rng.child_rng(seed, *labels)` derives an independent generator from the master seed and a CRC32 of each label (for example `("match", "P03", "M006")`). Each player's match, strokes, thermal and history use their own streams, so a scenario that changes one player's modifiers leaves every other player's data byte-identical (tested).

## Error handling

`core.state.page` wraps every page: dataset build failures and render errors are shown with `st.error` plus an expandable traceback; other pages keep working. The CV model is loaded only on demand, and a missing `ultralytics` package or weights file shows a status message instead of failing.
