# Decisions

| ID | Decision | Reason |
|---|---|---|
| D1 | Point-by-point probabilistic match model with real scoring, not ball physics | Coaches reason in points, games, serve and rally patterns; a point model gives realistic match statistics at low cost (8 matches x 6 in about 8 s). |
| D2 | Couple shot placement with receiver movement (reach, reaction, max speed) | Winners and forced errors then follow from court geometry, and tracking, movement load and tactical maps stay consistent with the points. |
| D3 | Store court tracking for the selected match day only | Keeps the bundle near 70 MB (Streamlit Cloud has about 1 GB); history uses daily summaries. |
| D4 | Wrist IMU on the dominant forearm plus a trunk IMU | Commercial tennis sensors sit on the wrist or racket; a trunk unit adds rotation timing for kinetic-chain sequencing. Joint loads are not derivable and are not shown. |
| D5 | Thermal compared as dominant minus non-dominant against the player's own baseline | Tennis is asymmetric; a left/right threshold would flag every player's serving arm. |
| D6 | Monitoring by individual-baseline z-scores with SD floors and direction | Players differ widely; floors avoid inflated z on very stable baselines; directions match what staff care about (more serves, slower movement). |
| D7 | Late-match rule requires a serve-speed drop plus one supporting signal | First-serve % and error counts over a third of a match are noisy (about +/-13 points); serve speed averages many serves and is far more stable, so requiring it removed false positives in baseline. |
| D8 | Movement decline uses the 7-day peak speed (maximum), not per-point peak speed | Per-point peak speed depends on rally demands and was too noisy to track capacity. |
| D9 | Rule-based recommendations behind a `Rule` protocol | Traceable and auditable now; a learned recommender can be added behind the same interface later. |
| D10 | Near / far player roles from frame position (or court y) instead of colour clustering | Singles has two players on opposite halves; kit colour is irrelevant and often similar. |
| D11 | Bundled sample is a 3-player subset | The full CSV export is about 39 MB; a subset keeps every table type under 10 MB and still exercises the CSV path end to end. |
| D12 | Baseline may show natural load spikes | A long three-set match legitimately raises a player's 7-day load; tests require no recommendation and at most one review flag in baseline rather than an artificially flat dataset. |
