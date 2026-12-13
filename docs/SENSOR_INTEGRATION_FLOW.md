# From purchased sensors to dashboards (tennis)

This is the plan for the weeks after the Phase 1 parts arrive (see `Lean_Prototype_Budget_INR_1L.xlsx`). The app
already has a slot for every sensor in the **Sensor Hub** page. Each slot runs the sensor's real wire format through
the real parser on synthetic packets ("placeholder mode"). Wiring a sensor means switching its slot to device mode.
No dashboard code changes.

```mermaid
flowchart TD
    A[Parts arrive: XIAO nRF52840 Sense, LSM6DSO32, battery, wrist strap] --> B[Bench test on USB]
    B --> C[Flash firmware/wrist_imu_ble]
    C --> D[Assemble wrist units and 2 upper-back units]
    D --> E[BLE notify, 200 Hz, 20-byte packets]
    E --> I[Sensor Hub connector: decode packets]
    T[Thermal camera CSV export] --> I
    R[Radar gun serve speeds, typed in] --> I
    I --> J[Map to app tables: imu_windows, strokes, thermal]
    J --> K{Quality checks: packet loss, saturation, clock sync}
    K -->|fail| B
    K -->|pass| L[DataBundle: CSV source now, DeviceSource next]
    L --> M[Analytics: stroke load, sequencing, monitoring]
    M --> N[Dashboards, reports, recommendations]
    V[Phone video] --> P[Video Biomechanics Lab: pose, angles, rules] --> N
```

## The layers

| Layer | What it is | Where in the code |
|---|---|---|
| Sensor + firmware | The XIAO reads its on-board IMU at 200 Hz and sends 20-byte BLE notifications (time, acceleration, rotation, sequence) | `firmware/wrist_imu_ble/wrist_imu_ble.ino` (starting point, not yet run on hardware) |
| Transport | BLE to a laptop running the app locally (`pip install bleak`); Wi-Fi MQTT later | `connectors/base.py` |
| Parser | IMU packet, BLE heart rate (0x2A37), thermal matrix CSV | `connectors/protocols.py` (unit-tested) |
| Mapping | Swing detection: wrist rotation peaks above 500 deg/s, at least 0.6 s apart. Each swing becomes a `strokes` row and a +-0.25 s `imu_windows` block, columns exactly as in `core/schema.py` | `connectors/registry.py` |
| Data source | Today: download the mapped CSVs and load them as the CSV source. Next: a `DeviceSource` in `core/sources.py` | `core/sources.py` |
| Analytics and pages | Unchanged. Stroke type is "unclassified" until a classifier is trained on labelled sessions | `analytics/`, `dashboard/` |

## Week-by-week

1. **Bench test (week 1).**
   - Flash the wrist firmware.
   - In the Sensor Hub "IMU" slot, use device mode with the unit's BLE address.
   - Check the packet sequence numbers for loss, and that lying flat reads about 1 g.
2. **Two players (week 2).**
   - Film 20 serves and 40 groundstrokes per player at 60 fps, with the radar gun on the serves.
   - Start each recording with three racket taps, so the IMU spike lines up the clocks.
   - Label the clips: that labelled set is the training data for the stroke classifier.
3. **Pilot squad (week 3).** Five players wear wrist units. Two of them also wear upper-back units, for the timing between trunk and wrist rotation. Take thermal images of the shoulder and forearm before and after.
4. **Club report (week 4).**
   - Use the Reports page plus Video Lab serve findings.
   - Agree with the coach which three numbers matter weekly.

## Known limits of the Phase 1 hardware
- The on-board IMU saturates at 16 g, and ball impact can exceed that. The LSM6DSO32 (32 g) is wired in for impact peaks.
- BLE at 200 Hz needs a short connection interval. If packets drop, log to flash and upload after the session.
- Device-mode code for BLE and MQTT follows the published protocols but has not been run against hardware yet. Expect small fixes in week 1.
