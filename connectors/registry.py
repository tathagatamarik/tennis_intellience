"""Tennis sensor registry and the mapping from connector records to the app's tables (core/schema.py).

The mapped tables have exactly the columns of TABLE_SPECS, so a DeviceSource can hand them to the existing analytics
unchanged. Provenance is 'measured' only in device mode; placeholder records are labelled 'simulated'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from connectors import base as B
from core.schema import TABLE_SPECS

SPORT = "tennis"
STROKE_GYRO_DPS = 500.0   # a swing: wrist angular speed above this
MIN_GAP_S = 0.6           # two strokes are at least this far apart
WINDOW_S = 0.25           # imu window kept either side of the peak


@dataclass
class Slot:
    key: str
    connector: type
    feeds: str
    budget_item: str
    phase: str


SLOTS = [
    Slot("wrist_imu", B.ImuBleConnector, "imu_windows, strokes -> Stroke & Biomechanics, Load",
         "Wrist unit: XIAO nRF52840 Sense + LSM6DSO32", "Phase 1"),
    Slot("back_imu", B.ImuBleConnector, "strokes.trunk_rot_dps, sequencing_lag_ms (2 test players)",
         "Upper-back XIAO unit", "Phase 1"),
    Slot("heart_rate", B.HeartRateBleConnector, "load_history (internal load)", "BLE heart-rate strap", "Phase 2"),
    Slot("thermal", B.ThermalExportConnector, "thermal -> Thermal Intelligence", "HIKMICRO Mini2 / TOPDON TC001",
         "Phase 1"),
    Slot("gateway", B.MqttGatewayConnector, "live summaries during practice", "Laptop + Wi-Fi (no extra cost)",
         "Phase 2"),
]


def _prov(mode: str) -> str:
    return "measured" if mode == "device" else "simulated"


def detect_strokes(imu: pd.DataFrame, rate_hz: float | None = None) -> list[int]:
    """Indices of swing peaks: wrist gyro magnitude above STROKE_GYRO_DPS, local maximum, MIN_GAP_S apart."""
    g = np.sqrt(imu["gx"] ** 2 + imu["gy"] ** 2 + imu["gz"] ** 2).to_numpy()
    t = imu["t_ms"].to_numpy() / 1000.0
    peaks, last = [], -1e9
    for i in range(1, len(g) - 1):
        if g[i] >= STROKE_GYRO_DPS and g[i] >= g[i - 1] and g[i] >= g[i + 1] and t[i] - last >= MIN_GAP_S:
            peaks.append(i)
            last = t[i]
    return peaks


def imu_to_tables(imu: pd.DataFrame, player_id: str, session_id: str, mode: str) -> dict[str, pd.DataFrame]:
    imu = imu.sort_values("t_ms").reset_index(drop=True)
    t = imu["t_ms"].to_numpy() / 1000.0
    g = np.sqrt(imu["gx"] ** 2 + imu["gy"] ** 2 + imu["gz"] ** 2).to_numpy()
    a = np.sqrt(imu["ax"] ** 2 + imu["ay"] ** 2 + imu["az"] ** 2).to_numpy()
    strokes, windows = [], []
    for n, i in enumerate(detect_strokes(imu)):
        sid = f"{session_id}-K{n + 1:04d}"
        sel = (t >= t[i] - WINDOW_S) & (t <= t[i] + WINDOW_S)
        above = sel & (g >= 0.3 * g[i])
        row = {c: np.nan for c in TABLE_SPECS["strokes"]}
        row.update({"stroke_id": sid, "session_id": session_id, "player_id": player_id, "t": float(t[i]),
                    "stroke": "unclassified", "shot_id": "", "set_no": 0, "wrist_angvel_dps": float(g[i]),
                    "impact_shock_g": float(a[sel].max()),
                    "swing_time_ms": float((t[above].max() - t[above].min()) * 1000) if above.any() else np.nan,
                    "provenance": _prov(mode)})
        strokes.append(row)
        w = imu.loc[sel, ["ax", "ay", "az", "gx", "gy", "gz"]].copy()
        w.insert(0, "t_rel", t[sel] - t[i])
        w.insert(0, "sample", np.arange(len(w)))
        w.insert(0, "stroke_id", sid)
        w["provenance"] = _prov(mode)
        windows.append(w)
    cols_w = list(TABLE_SPECS["imu_windows"])
    return {"strokes": pd.DataFrame(strokes, columns=list(TABLE_SPECS["strokes"])),
            "imu_windows": pd.concat(windows)[cols_w] if windows else pd.DataFrame(columns=cols_w)}


def map_records(slot_key: str, records: list[dict], mode: str, player_id: str = "P01",
                session_id: str = "S-LIVE") -> dict[str, pd.DataFrame]:
    if not records:
        return {}
    if slot_key in ("wrist_imu", "back_imu"):
        out = imu_to_tables(pd.DataFrame(records), player_id, session_id, mode)
        if slot_key == "back_imu":
            s = out["strokes"]
            return {"trunk_rotation": pd.DataFrame({"player_id": player_id, "t": s["t"],
                                                    "trunk_rot_dps": s["wrist_angvel_dps"],
                                                    "provenance": _prov(mode)})}
        return out
    if slot_key == "heart_rate":
        hr = pd.DataFrame(records)
        return {"heart_rate_summary": pd.DataFrame([{
            "player_id": player_id, "session_id": session_id, "hr_mean_bpm": hr["hr_bpm"].mean(),
            "hr_max_bpm": hr["hr_bpm"].max(), "samples": len(hr), "provenance": _prov(mode)}])}
    if slot_key == "thermal":
        s = records[0]
        return {"thermal": pd.DataFrame([{
            "player_id": player_id, "session_id": session_id, "date": pd.Timestamp.today().normalize(),
            "day_index": 0, "region": "shoulder_posterior", "side": "both", "pre_c": np.nan, "post_c": s["mean_c"],
            "delta_c": np.nan, "side_diff_c": s["left_mean_c"] - s["right_mean_c"], "provenance": _prov(mode)}])}
    if slot_key == "gateway":
        return {"live_summaries": pd.DataFrame(records)}
    return {}
