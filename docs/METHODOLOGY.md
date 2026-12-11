# Methodology

Every metric shown in the UI is defined here. Thresholds live in `config/thresholds.yaml` and `config/scoring.yaml`; pages do not hardcode them. All data in this prototype is simulated unless labelled `video_derived`.

Provenance values: `simulated` (generator output), `video_derived` (computer-vision output), `algorithmic_estimate` (engine-computed feature, score or flag), `measured` (reserved for real devices).

## 1. Simulation summary

- **Squad and opponents.** 8 squad players (right- and left-handed, one- and two-handed backhands, four playing styles: aggressive baseliner, counterpuncher, big server, all-court). Each match is against a separate simulated opponent. Profiles come from per-player child RNG streams, so changing one player never changes another.
- **Match model.** Point by point with real scoring: games with deuce / advantage, sets to 6 with a tiebreak at 6-6 (or to 4 with a tiebreak at 4-4 in `short_sets`), best of 3 sets, server alternation, tiebreak serve rotation, deuce / ad sides. Each serve has a target (wide / body / T), speed and in / fault outcome; aces and unreturned serves depend on serve speed, placement and the returner's profile.
- **Shot placement and movement are coupled.** Each rally shot is generated in the hitter's frame with a stroke, direction (cross / middle / line), depth and speed. The receiver must cover the distance to the ball with their maximum speed, a 0.18 s reaction delay and 0.9 m racket reach; the resulting "stretch" drives winners (ball unreachable) and forced errors. Unforced-error probability depends on stroke, accumulated fatigue, pressure (break points, tiebreaks, composure) and rally length.
- **Fatigue.** Accumulates with in-point movement load; reduces movement speed, serve speed and first-serve percentage, and raises unforced errors. Endurance scales the rate.
- **Court tracking.** Positions at 10 Hz during points for both players, from movement keyframes, linearly interpolated and smoothed with a 1.1 s triangular kernel (two passes); speed and acceleration by central differences. Between-point walking is not tracked.
- **Wrist / trunk IMU.** Every stroke in matches and training produces features (see section 3). For the selected match and the two latest training sessions, raw 200 Hz windows of +/-0.4 s around impact are stored (4 per stroke type per player); stored peaks are reproduced exactly by the windows.
- **Thermal.** Pre / post surface temperature per region (shoulder, elbow, forearm, lower back, quadriceps, knee, calf) and side (dominant, non-dominant). The dominant shoulder, elbow and forearm respond more than the other side, scaled by load and serve volume.
- **History.** 42 days with one match every 7 days (6 matches) and a weekly microcycle (match, recovery, off, technical, physical, serve / tactical, activation). Training volumes (strokes, serves, high-intensity movements, distance, RPE) vary week to week. sRPE = RPE x minutes.
- **Scenarios** change only the target players' modifiers (see section 9).

## 2. Match statistics

| Metric | Definition |
|---|---|
| 1st serve in % | First serves in / service points |
| 1st / 2nd serve points won % | Points won by the server after a first serve in / after a first-serve fault (double faults count as lost) |
| Aces, double faults | Points ended by an ace / double fault by that side |
| Service / return points won % | Points won when serving / receiving |
| Break points saved / converted | Break points won when serving / when receiving |
| Winners, unforced and forced errors | Point-ending shot type by the side that ended the point |
| Pressure points won % | Break points, points from 30-30 onwards (including deuce), and late tiebreak points (point total >= 8 or either side on 5+) |
| Rally length | Shots in play including the serve (faults excluded); buckets 0-4, 5-8, 9+ (configurable) |
| Momentum | Running difference of points won minus lost |
| Match thirds | Equal blocks of the match's points; 1st serve %, 1st serve speed, unforced errors per 100 rally shots, points won % |

## 3. Stroke biomechanics

Sensors: a wrist-worn IMU on the dominant forearm and a trunk IMU on the upper back. They support racket-speed estimates, wrist and forearm angular velocities, impact shock, swing timing and trunk-to-wrist sequencing. They do not support joint torques, elbow or shoulder loading.

| Feature | Meaning |
|---|---|
| Racket-speed proxy (km/h) | Racket-head speed estimated from wrist kinematics |
| Wrist angular velocity, pronation velocity (deg/s) | Peak flexion-extension and pronation-supination rates |
| Impact shock (g) | Peak acceleration at ball contact |
| Sweet-spot proxy (0-1) | Shock decay pattern; higher = more central contact (proxy, not measured contact location) |
| Swing time (ms) | Backswing start to contact |
| Trunk rotation velocity (deg/s) | Peak trunk yaw rate |
| Trunk-to-wrist lag (ms) | Time from the trunk-rotation peak to the wrist peak (kinetic-chain sequencing; ideal reference 85 ms) |
| Knee-drive proxy (g) | Trunk vertical acceleration on the serve |

Scorecards (session aggregates; each feature mapped linearly from `poor` = 0 to `good` = 100, clipped; a dimension is the mean of its features):

| Dimension | Features `[good, poor]` |
|---|---|
| Serve consistency | CV of serve racket speed [0.035, 0.11]; CV of knee drive [0.07, 0.22] |
| Kinetic-chain sequencing | CV of serve trunk-to-wrist lag [0.10, 0.32]; mean lag offset from 85 ms [8, 40] |
| Forehand quality | mean sweet-spot proxy [0.86, 0.62]; CV of impact shock [0.10, 0.30] |
| Backhand quality | same as forehand, backhands only |
| Swing rhythm | CV of groundstroke swing time [0.07, 0.22] |

Each score carries the label "Simulated indicator, not a clinically validated measurement." The early-vs-late comparison contrasts feature means in the first and last set (matches) or first and final third (training); it is descriptive.

## 4. Movement

High-intensity movement: a run of tracking samples with speed >= 4.0 m/s or |acceleration| >= 3.0 m/s^2 lasting at least 0.3 s (runs separated by < 0.4 s merged), counted per point. Speed zones: walk < 1.5, shuffle 1.5-3, run 3-4, fast 4-5, sprint >= 5 m/s. Heatmaps are time shares on a to-scale court (ITF dimensions; the squad player's baseline at the bottom).

## 5. Load and fatigue monitoring

- **Variables:** 7-day serve count, stroke count, sRPE load and high-intensity movements (sums); 7-day peak court-movement speed (maximum); serve racket-speed proxy, serve lag variability, groundstroke impact-shock variability and dominant-shoulder thermal difference (session values).
- **Baseline:** each player's own prior 28 days (days -34..-7). Load sums are compared with the distribution of 7-day rolling sums (or maxima) in the baseline; session variables compare the mean of the last 7 days' sessions with baseline session values. `z = (current - mean) / max(sd, floor * |mean|)`; floors (default 12 %, 22 % for load sums, 3.5 % for peak speed, 1.5 % for serve speed) stop very stable baselines from inflating z.
- **Direction:** each variable is monitored up, down or both; only deviations in that direction count.
- **Classification:** *Normal monitoring*; *Attention required* (one variable at directional z >= 1.5, or a monotonic trend over 5 sessions of at least 1 baseline SD); *Sports-science review recommended* (any variable at z >= 2.0, or 2 variables at z >= 1.5).
- Natural variation shows up honestly: in the default baseline dataset P03's long three-set match on the last day raises 7-day serve and movement load enough to reach review, while no recommendation fires.
- The acute:chronic ratio (rolling and EWMA, sRPE) is shown only as a workload-change descriptor.
- The system outputs monitoring flags and explanations only: no probability, percentage or forecast of injury, and no machine-learning injury model.

## 6. Thermal

Per region and side: pre, post, delta and the dominant-minus-non-dominant post-session difference. Because the dominant arm normally responds more, the difference is compared with the player's own baseline (days -34..-7); a difference >= 0.4 degC above baseline is an "observation for review". Skin temperature cannot establish injury, inflammation or tissue temperature.

## 7. Tactical

Serve placement share and points won by side and target (first serves in); serve landing points; groundstroke direction and landing points; return outcomes (depth or error); serve + 1 (the server's first rally shot) by stroke and points won; pressure-situation win rates; backhand unforced-error rate per backhand before and from shot 5 of a rally; share of opponent groundstrokes to the player's backhand half. Insights are rule-based: predictable serve pattern (one target > 55 % on a side with >= 12 serves), most effective first serve, opponent targeting (> 58 % to the backhand), long-rally win rate, pressure-point gap (>= 6 points).

## 8. Recommendations

Rule protocol `evaluate(context) -> list[Recommendation]`; each carries category, severity, observation, triggering metrics, why it matters, suggested intervention, monitoring plan, provenance and disclaimer. Health-related items are routed to the medical / physiotherapy team.

| Rule | Trigger | Category |
|---|---|---|
| R1 Serve volume | 7-day serve count z >= 2.0 | workload |
| R2 Serve mechanics | serve lag variability z >= 1.5 and (serve speed z <= -1.0 or kinetic-chain score <= 60 over the last 7 days) | technique |
| R3 Shoulder thermal observation | dominant-shoulder difference z >= 1.5 | thermal_observation |
| R4 Backhand in extended rallies | last 3 matches: backhand UE rate from shot 5 >= 1.8x the earlier rate and >= 1.5x the first 3 matches' rate, with >= 25 backhands | tactical |
| R5 Late-match decline | selected match, final vs first third: 1st-serve speed down >= 4.5 % (required) plus 1st-serve % down >= 10 points or UE rate up >= 40 % | conditioning |
| R6 Movement decline | 7-day peak speed z <= -1.5 and a negative weekly peak-speed slope over 4 weeks | movement |
| R7 Technique improvement | >= 2 scorecard dimensions up >= 8 points (last 14 days vs days -34..-15) | technique |

## 9. Scenarios

| Scenario | Default target | Injection |
|---|---|---|
| serve_overload | P03 | training serve volume about doubles over the last 7 days; small serve-speed drop and shoulder response late |
| serve_mechanics_change | P05 | over 2 weeks: more variable and later trunk-to-wrist lag, serve speed down about 7 %, higher shoulder response |
| backhand_breakdown | P06 | last 2 weeks: backhand UE probability from shot 5 multiplied by 3.4 |
| late_match_fatigue | P04 | selected match: fatigue accumulates much faster |
| declining_movement | P07 | last 10 days: movement speed down about 10 %, high-intensity movements down about 45 % |
| technique_improvement | P02 | last 2 weeks: lower serve and groundstroke variability, better sweet-spot proxy |
| combined_demo | all of the above | |

## 10. Sensor fusion

A 90 s baseline-rally drill for one player: wearable positions (0.3 m noise plus slow drift) and video positions (0.6 s clock offset, 8 % dropouts) at 10 Hz. The video clock is aligned by maximising the cross-correlation of speed; a constant-velocity Kalman filter fuses both sources. RMSE against simulated truth is reported for each track. Video and wearable positions are not equivalent measurements.

## 11. Computer vision

COCO `person` (0) and `sports ball` (32) with YOLO nano weights; ByteTrack with an IoU fallback. Player roles: the two most persistent person tracks are the players; the one lower in the frame is the near player; others are "Other" (umpire, ball kids). With a homography, roles use court y. Court mapping uses `cv2.findHomography` from >= 4 correspondences (templates: singles corners, doubles corners, near half with the service T, service boxes). Per-track distance and speed come from mapped foot points with a 3-sample moving average, discarding steps above 9 m/s. Without calibration, outputs stay in pixel space and are labelled as such.
