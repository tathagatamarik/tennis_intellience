# Hardware integration

How real tennis devices replace `SimulatedSource`. Everything downstream of the `DataSource` boundary (bundle build, validation, analytics, pages, reports) stays unchanged.

## 1. Replacing the simulator

The fastest pilot route is to write device exports into the CSV layout of `DataBundle.export_csv()` (column specs in `core/schema.py: TABLE_SPECS`) and load them with the existing `CSVSource`. For a live integration, implement a `DeviceSource(DataSource)` that returns the same tables with `provenance = "measured"`:

| Table | Content | Device / source |
|---|---|---|
| `players`, `opponents` | roster, handedness, backhand type, style | academy roster |
| `sessions` | one row per match or training session, duration, RPE | calendar plus a post-session RPE app |
| `matches`, `points`, `shots` | scores, point-by-point outcomes, shot type / direction / speed / landing | ball-tracking or line-calling system, or manual tagging from video |
| `tracking` | player court positions at 10 Hz or more | camera-based player tracking (or UWB / local positioning on a training court) |
| `strokes` | per-stroke wrist / trunk features | wrist-worn or racket-mounted IMU, features computed per section 5 |
| `imu_windows` | raw 200 Hz+ windows around impacts | wrist / trunk IMU raw stream |
| `thermal` | region x side pre / post temperatures | thermal camera software export |
| `load_history` | daily strokes, serves, sRPE, high-intensity movements, distance, peak speed | aggregated from the above |

## 2. Sensors and placement

- **Wrist IMU (dominant forearm, dorsal side, just proximal to the wrist joint):** accelerometer at least +/-32 g (impact peaks exceed 16 g) and gyroscope at least +/-4000 deg/s, sampled at 200 Hz or more (500 Hz+ helps resolve impact shock and its decay). Fix with a tight strap or sleeve; record which side is dominant.
- **Racket-mounted sensor (handle butt cap or string dampener)** is an alternative for racket-speed and impact location; label features by source because they are not interchangeable with wrist-derived proxies.
- **Trunk IMU (upper thoracic spine, vest pocket):** trunk rotation rate and timing for kinetic-chain sequencing; knee-drive proxy on the serve.
- These sensors do **not** support joint torques, elbow or shoulder loading. The app never derives them.
- **Calibration:** 5 s static pose for gravity and sensor-to-segment orientation; a few shadow swings to align the forearm axis; repeat when the strap is refitted.

## 3. Time synchronisation and coordinates

- Use a common UTC clock. Separate devices (wrist IMU, trunk IMU, tracking cameras, thermal camera) need a sync event at the start (three racket taps on the strings, visible as impacts in the IMU and on video) and a drift check at the end.
- Strokes from the wrist IMU are matched to shots from the tracking / tagging system by nearest impact time (tolerance about 50 ms) and stroke type.
- Video and wearable tracks can be aligned automatically by cross-correlating speed, as in `analytics/fusion.py` (`estimate_lag`).
- Court coordinates follow ITF dimensions (23.77 m x 10.97 m doubles, 8.23 m singles). Calibrate each camera with at least the four singles corners; store which end the squad player is on per set (players change ends after odd games) and normalise so the squad player is at y = 0.

## 4. Thermal protocol

10-15 minutes acclimatisation at 18-22 degC, fixed camera distance and angle, no ice / massage / compression before capture, pre-session and a fixed post-session delay (for example 10 minutes). Record ambient temperature and humidity. Region masks for shoulder, elbow, forearm, lower back, quadriceps, knee and calf, dominant and non-dominant, drawn from a consistent template.

## 5. Feature extraction on real IMU data

1. Rotate raw signals into the segment frame using the calibration.
2. Detect impacts as acceleration-magnitude peaks above a threshold with a refractory period (about 0.5 s), and classify stroke type (serve, forehand, backhand, volley, smash) from gyroscope pattern or by matching to tagged shots.
3. Cut windows of +/-0.4 s around impact and compute: peak wrist angular velocity, peak pronation velocity, impact shock and decay, swing time (backswing start to impact), trunk rotation peak and its lag to the wrist peak, trunk vertical acceleration on serves.
4. Racket-speed estimates need a model from wrist kinematics to racket head (lever length, wrist angle); validate it against radar or high-speed video before reporting it.
5. Write per-stroke rows to `strokes`; daily aggregates go to `load_history`.

## 6. Edge versus cloud processing

| Stage | Where | Why |
|---|---|---|
| Sampling, timestamping, impact detection | Device | Bandwidth and battery; only windows around impacts need to be stored |
| Stroke classification, per-stroke features | Edge (courtside tablet or phone) | Immediate feedback for the coach; cuts data volume by more than 95 % |
| Bundle build, validation, monitoring rules, reports | Academy server or cloud | 28-day history, consistent algorithm versions, audit trail |
| Video detection and tracking | GPU server (batch) | Too heavy for Streamlit Community Cloud |

Workload and movement data are health-adjacent personal data: keep them in a controlled environment with role-based access and a retention policy. For minors, guardian consent is required.

## 7. Validation study plan (required before any health-related or clinical claim)

The prototype makes no clinical claim. Before using real data for decisions:

1. **Technical validity.** Compare wrist-derived racket-speed and ball-speed estimates with radar or high-speed video; stroke classification with tagged video (precision / recall per stroke type); tracking positions and speeds with a reference system over standardised movement drills. Report bias and limits of agreement.
2. **Reliability.** Test-retest of each stroke feature and scorecard within players across days (ICC, typical error, smallest worthwhile change). Reset `sd_floor_cv` and score bands from these numbers.
3. **Sensitivity to change.** Controlled fatigue protocols (for example extended serve sessions, on-court repeated-sprint drills) to check that within-session indicators move beyond the typical error.
4. **Prospective observational study.** At least one or two seasons across several squads, with complaint and time-loss definitions recorded by medical staff following tennis consensus statements for epidemiological studies. Pre-register variables and analysis, account for repeated measures and known workload-ratio problems, and report discrimination and calibration of any model with uncertainty. Only after external validation could a statement about association with injury be made.
5. **Governance.** Ethics approval, informed consent (guardian consent for juniors), a data protection impact assessment, and a clear rule that flags support but never replace the judgement of qualified coaching, medical and sports-science staff.
