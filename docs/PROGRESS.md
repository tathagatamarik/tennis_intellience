# Progress

| Area | Status |
|---|---|
| Data layer (schema, sources, bundle, validation, CSV export / import) | Done |
| Simulator (players, point-by-point match engine, strokes, thermal, 42-day history, 7 scenarios) | Done |
| Analytics (match stats, movement, strokes, monitoring, thermal, tactical, fusion, recommendations) | Done |
| Visualizations (theme, to-scale court, charts, thermal body map) | Done |
| Computer vision (YOLO, ByteTrack / IoU fallback, near / far roles, court homography) | Done; tested with a mocked model |
| Reports (player and squad PDF + CSV) | Done |
| 11 dashboard pages | Done; AppTest smoke tests pass |
| Tests | Unit, scenario, integration, CV, guardrails, architecture and page tests |
| Docs, sample data, deploy files | Done |

## Scenario checks (seed 42)

Each scenario fires its intended rule on its target player and the baseline fires none: serve_overload -> R1 (P03), serve_mechanics_change -> R2 + R3 (P05), backhand_breakdown -> R4 (P06), late_match_fatigue -> R5 (P04), declining_movement -> R6 (P07), technique_improvement -> R7 (P02); combined_demo fires all seven. Seeds 7, 123 and 2026 were spot-checked; with other seeds an individual rule can occasionally miss or fire for a different player, which is expected from a stochastic simulator.

## Not done

- Real-device ingestion (see HARDWARE_INTEGRATION.md).
- Tennis-specific detection weights, ball and bounce detection from video, automatic court-line calibration.
- Doubles.
