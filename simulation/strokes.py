"""Wrist-worn IMU (dominant forearm) plus trunk IMU stroke features, and 200 Hz event windows.

Features are proxies a wrist / racket sensor can give: racket-speed estimate, wrist angular velocity, forearm
pronation rate, impact shock and its decay (sweet-spot proxy), swing time, trunk rotation rate and the lag from
trunk-rotation peak to wrist peak (kinetic-chain sequencing). Knee drive is a trunk vertical-acceleration proxy.
No joint torques, elbow or shoulder loads are derived.
"""
from __future__ import annotations

import numpy as np

from simulation.players import Profile

BASE = {
    #            racket/ball  wrist dps  pronation  shock g  swing ms  trunk dps
    "serve":    (0.72, 2150, 1900, 32, 210, 720),
    "forehand": (0.90, 1650, 900, 24, 240, 640),
    "backhand": (0.90, 1350, 700, 22, 250, 600),
    "volley":   (0.95, 700, 400, 18, 150, 300),
    "smash":    (0.75, 1950, 1600, 30, 200, 650),
}
TRAINING_BALL_KMH = {"serve": 0.92, "forehand": 112.0, "backhand": 104.0, "volley": 80.0, "smash": 135.0}


def stroke_features(prof: Profile, stroke: str, ball_kmh: np.ndarray, fatigue: np.ndarray, mods: dict,
                    rng: np.random.Generator, ideal_lag: float = 85.0) -> dict[str, np.ndarray]:
    """Vectorised features for n strokes of one type (ball_kmh and fatigue are arrays of length n)."""
    ball_kmh = np.asarray(ball_kmh, dtype=float)
    fatigue = np.asarray(fatigue, dtype=float)
    n = len(ball_kmh)
    k_rs, wv, pr, sh, sw, tr = BASE[stroke]
    fat = 1 - 0.06 * fatigue
    serve_like = stroke in ("serve", "smash")
    sd_r = 0.025 * (mods["serve_cv"] if serve_like else 1.0) * (1 + 0.6 * fatigue)
    rel = 1.0 + rng.normal(0.0, 1.0, n) * sd_r
    racket = ball_kmh * k_rs * rel
    shock_sd = 0.16 * (mods["shock_cv"] if not serve_like else 1.0) * (1 + 0.4 * fatigue)
    sweet = np.clip(rng.beta(14, 3, n) + mods["sweet_spot_add"] - 0.06 * fatigue, 0.3, 0.99)
    lag_sd = 0.12 * ideal_lag * mods["lag_sd"] * (1 + 0.5 * fatigue)
    if stroke in ("serve", "forehand", "backhand", "smash"):
        lag = ideal_lag + mods["lag_mean_add"] + 6 * fatigue + rng.normal(0, 1, n) * lag_sd
    else:
        lag = rng.normal(40, 10, n)
    if stroke == "serve":
        knee = 2.4 * (prof.height_cm / 185) ** 0.3 * fat + rng.normal(0, 1, n) * 0.22 * mods["serve_cv"]
    else:
        knee = np.full(n, np.nan)
    return {
        "racket_speed_kmh": np.round(racket, 1),
        "wrist_angvel_dps": np.round(wv * rel * rng.normal(1, 0.05, n) * fat, 0),
        "pronation_dps": np.round(pr * rng.normal(1, 0.08, n) * fat, 0),
        "impact_shock_g": np.round(np.maximum(4.0, sh * (1 + rng.normal(0, 1, n) * shock_sd) * (1.15 - 0.3 * sweet)), 2),
        "sweet_spot_proxy": np.round(sweet, 3),
        "swing_time_ms": np.round(sw * (1 + rng.normal(0, 1, n) * 0.08 * mods["swing_cv"] * (1 + 0.4 * fatigue)), 0),
        "trunk_rot_dps": np.round(tr * rng.normal(1, 0.07, n) * fat, 0),
        "sequencing_lag_ms": np.round(np.maximum(5.0, lag), 1),
        "knee_drive_g": np.round(knee, 3),
    }


def synthesize_window(stroke: str, f: dict, rng: np.random.Generator, hz: int, half_s: float) -> dict[str, np.ndarray]:
    """200 Hz wrist IMU window centred on ball contact, built so its peaks equal the stored features:
    max |g| magnitude around contact = wrist angular velocity, pronation channel peak = pronation rate,
    impact spike = impact shock (g) decaying faster for sweet-spot hits."""
    n = int(round(2 * half_s * hz)) + 1
    t = np.linspace(-half_s, half_s, n)
    sw = f["swing_time_ms"] / 1000.0
    lag = f["sequencing_lag_ms"] / 1000.0
    # swing angular velocity (bell shape peaking just before contact)
    w = f["wrist_angvel_dps"] * np.exp(-0.5 * ((t + 0.01) / (sw / 2.6)) ** 2)
    gz = w
    gx = f["pronation_dps"] * np.exp(-0.5 * ((t - 0.005) / (sw / 4.0)) ** 2)
    gy = 0.25 * f["wrist_angvel_dps"] * np.exp(-0.5 * ((t + lag) / (sw / 2.0)) ** 2)   # trunk-coupled component
    # accelerations (g): centripetal swing + impact spike
    decay = 0.004 + 0.012 * (1 - f["sweet_spot_proxy"])
    spike = np.where(t >= 0, f["impact_shock_g"] * np.exp(-t / decay) * np.cos(2 * np.pi * 180 * t), 0.0)
    ax = 0.004 * w + spike
    ay = 0.3 * np.sin(2 * np.pi * 2 * t) + 0.5 * spike * 0.2
    az = 1.0 + 0.002 * w * 0.5
    noise = lambda s: rng.normal(0, s, n)  # noqa: E731
    out = {"t_rel": t, "ax": ax + noise(0.05), "ay": ay + noise(0.05), "az": az + noise(0.05),
           "gx": gx + noise(5), "gy": gy + noise(5), "gz": gz + noise(5)}
    # pin the peaks exactly to the features (noise must not change the stored values)
    i0 = int(np.argmin(np.abs(t)))
    for ch, key, idx in (("gz", "wrist_angvel_dps", None), ("gx", "pronation_dps", None), ("ax", "impact_shock_g", i0)):
        peak = f[key]
        j = int(np.argmax(out[ch])) if idx is None else idx
        out[ch] = np.minimum(out[ch], 0.985 * peak)
        out[ch][j] = peak
    return out


def features_from_window(w: dict[str, np.ndarray]) -> dict:
    """Recompute the embedded features from a window (used by tests and as the real-device extractor)."""
    return {"wrist_angvel_dps": float(np.max(w["gz"])), "pronation_dps": float(np.max(w["gx"])),
            "impact_shock_g": float(np.max(w["ax"]))}
