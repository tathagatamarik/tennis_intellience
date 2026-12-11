"""Generate the complete simulated dataset for one (seed, scenario, format, targets) configuration.

Calendar: 42 days ending on the selected match day (day 0). A tournament match every 7 days (M001..M006) and a
weekly microcycle between them. Every squad player plays their own match against their own opponent, with their
own random streams, so scenario injections stay local to the targeted player.
"""
from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import numpy as np
import pandas as pd

from config.settings import SETTINGS, load_thresholds
from simulation.match_engine import MatchSim
from simulation.players import opponent, squad
from simulation.rng import child_rng
from simulation.scenarios import DEFAULT_MODS, ScenarioSpec
from simulation.strokes import TRAINING_BALL_KMH, stroke_features, synthesize_window
from simulation.thermal import session_thermal

SIM = "simulated"
MATCH_DAYS = (-35, -28, -21, -14, -7, 0)
SURFACES = ("hard", "clay", "hard", "indoor hard", "clay", "hard")
LABEL_BY_OFFSET = {0: "match", -1: "activation", -2: "serve_tactical", -3: "physical", -4: "technical", -5: "off",
                   -6: "recovery"}
TRAINING = {  # mean volumes per session label
    "technical": dict(duration=100, strokes=620, serves=40, hi=230, distance=2600, rpe=6.0, vmax=0.80),
    "physical": dict(duration=75, strokes=180, serves=0, hi=380, distance=3400, rpe=7.0, vmax=0.92),
    "serve_tactical": dict(duration=90, strokes=380, serves=150, hi=150, distance=1900, rpe=5.5, vmax=0.78),
    "activation": dict(duration=50, strokes=220, serves=45, hi=100, distance=1100, rpe=3.5, vmax=0.82),
    "recovery": dict(duration=45, strokes=90, serves=0, hi=20, distance=500, rpe=2.0, vmax=0.55),
}
GROUND_MIX = (("forehand", 0.52), ("backhand", 0.40), ("volley", 0.06), ("smash", 0.02))
FEATURE_COLS = ("racket_speed_kmh", "wrist_angvel_dps", "pronation_dps", "impact_shock_g", "sweet_spot_proxy",
                "swing_time_ms", "trunk_rot_dps", "sequencing_lag_ms", "knee_drive_g")


def _calendar(ref: str, days: int) -> pd.DataFrame:
    d0 = date.fromisoformat(ref)
    rows, m, tcount = [], 0, 0
    for day in range(-(days - 1), 1):
        nxt = min(md for md in MATCH_DAYS if md >= day)
        label = LABEL_BY_OFFSET[day - nxt]
        if label == "match":
            m += 1
            sid = f"M{m:03d}"
        elif label == "off":
            sid = ""
        else:
            tcount += 1
            sid = f"T{tcount:03d}"
        rows.append({"day_index": day, "date": (d0 + timedelta(days=day)).isoformat(), "label": label, "session_id": sid})
    return pd.DataFrame(rows)


def _week_factor(seed: int, day: int) -> float:
    w = (day + 41) // 7
    return float(np.clip(child_rng(seed, "week", w).normal(1.0, 0.05), 0.88, 1.12))


def generate_dataset(seed: int = 42, scenario: str = "baseline", fmt: str | None = None,
                     targets: list[str] | None = None) -> dict[str, pd.DataFrame]:
    cfg = SETTINGS.simulation
    fmt = fmt or cfg.default_format
    T = load_thresholds()
    spec = ScenarioSpec.build(scenario, targets)
    profiles = squad(seed)
    cal = _calendar(cfg.reference_date, cfg.history_days)
    sel_match = cal.loc[cal["day_index"] == 0, "session_id"].iloc[0]
    full_res_train = cal[(cal["label"] != "match") & (cal["session_id"] != "") & (cal["day_index"] < 0)] \
        .sort_values("day_index").tail(cfg.full_res_training_sessions)["session_id"].tolist()
    full_res = {sel_match, *full_res_train}

    players, opps, matches, points, shots, tracks, strokes, thermal, load, windows = ([] for _ in range(10))
    for p in profiles:
        players.append({"player_id": p.pid, "name": p.name, "hand": p.hand, "backhand": p.backhand, "style": p.style,
                        "age": p.age, "height_cm": p.height_cm, "mass_kg": p.mass_kg, "rating": round(p.rating, 0),
                        "serve_speed_kmh": round(p.serve_kmh, 1), "move_speed_ms": round(p.move, 2),
                        "endurance": round(p.endurance, 2), "baseline_flags": "", "provenance": SIM})

    stroke_n = 0
    for p in profiles:
        for row in cal.itertuples():
            day, sid, label = int(row.day_index), row.session_id, row.label
            mods = spec.modifiers(p.pid, day)
            wf = _week_factor(seed, day)
            if label == "off":
                load.append(_load_row(p.pid, row, "off", 0, 0, 0, 0, 0, 0, 0, 0, np.nan))
                continue
            rng_s = child_rng(seed, "strokes", p.pid, sid)
            if label == "match":
                k = MATCH_DAYS.index(day)
                oid = f"OPP-{sid}-{p.pid}"
                op = opponent(seed, oid)
                surface = SURFACES[k]
                pp = dataclasses.replace(p, ace=p.ace * (0.7 if "clay" in surface else 1.0))
                op = dataclasses.replace(op, ace=op.ace * (0.7 if "clay" in surface else 1.0))
                opps.append({"opponent_id": oid, "name": op.name, "hand": op.hand, "backhand": op.backhand,
                             "style": op.style, "rating": round(op.rating, 0), "provenance": SIM})
                rng_m = child_rng(seed, "match", p.pid, sid)
                sim = MatchSim(pp, op, mods, dict(DEFAULT_MODS), rng_m, sid, fmt, track=(sid == sel_match),
                               hz=cfg.tracking_hz, thresholds=T)
                res = sim.play("player" if rng_m.random() < 0.5 else "opponent")
                s = res.summary
                matches.append({"session_id": sid, "player_id": p.pid, "opponent_id": oid, "surface": surface,
                                "score": s["score"], "won": s["won"], "sets_won": s["sets_won"], "sets_lost": s["sets_lost"],
                                "games_won": s["games_won"], "games_lost": s["games_lost"], "n_points": s["n_points"],
                                "duration_min": s["duration_min"], "provenance": SIM})
                points += res.points
                shots += res.shots
                for tr in res.tracks:
                    tracks.append(pd.DataFrame({
                        "session_id": sid, "player_id": p.pid, "who": tr["who"], "point_id": tr["point_id"],
                        "t": np.round(tr["t"], 2), "x": np.round(tr["x"], 3), "y": np.round(tr["y"], 3),
                        "speed_ms": np.round(tr["speed"], 3), "accel_ms2": np.round(tr["accel"], 3),
                        "dist_m": np.round(tr["step"], 4), "provenance": SIM}))
                set_of = {r["point_id"]: r["set_no"] for r in res.points}
                sq = pd.DataFrame(res.squad_shots, columns=["shot_id", "t", "stroke", "speed", "fatigue", "serve_no"])
                sq["set_no"] = sq["shot_id"].str.rsplit("-", n=1).str[0].map(set_of).astype(int)
                st = _features(p, sq, mods, rng_s, sid)
                serves = sq[sq["stroke"] == "serve"]
                first = serves[serves["serve_no"] == 1]["speed"]
                rpe = float(np.clip(7.0 + 1.5 * (s["duration_min"] / 110 - 1) + mods["rpe_add"] + rng_s.normal(0, 0.4), 1, 10))
                load.append(_load_row(p.pid, row, "match", s["duration_min"], s["court_time_min"], len(sq), len(serves),
                                      s["hi_moves"], s["distance_m"], s["max_speed_ms"], rpe,
                                      float(first.mean()) if len(first) else np.nan))
                load_rel, serve_rel = rpe * s["duration_min"] / 520.0, len(serves) / 90.0
            else:
                prof = TRAINING[label]
                rl = child_rng(seed, "load", p.pid, day)
                noise = lambda sd: float(np.exp(rl.normal(0, sd) - sd ** 2 / 2))  # noqa: E731
                n_serve = int(round(prof["serves"] * wf * mods["serve_volume"] * noise(0.12)))
                n_ground = int(round((prof["strokes"] - prof["serves"]) * wf * mods["stroke_volume"] * noise(0.10)))
                dur = float(prof["duration"])
                types = rl.choice([g for g, _ in GROUND_MIX], size=n_ground, p=[w for _, w in GROUND_MIX])
                st_types = np.r_[np.full(n_serve, "serve"), types]
                order = rl.permutation(len(st_types))
                st_types = st_types[order]
                tt = np.sort(rl.uniform(0, dur * 60, len(st_types)))
                ball = np.array([p.serve_kmh * TRAINING_BALL_KMH["serve"] * mods["serve_speed"] if s_ == "serve"
                                 else TRAINING_BALL_KMH[s_] for s_ in st_types]) * rl.normal(1, 0.05, len(st_types))
                fatigue = 0.3 * (tt / max(dur * 60, 1)) * (1.25 - p.endurance)
                sq = pd.DataFrame({"shot_id": "", "t": tt, "stroke": st_types, "speed": ball, "fatigue": fatigue,
                                   "serve_no": 0, "set_no": 0})
                st = _features(p, sq, mods, rng_s, sid)
                hi = int(round(prof["hi"] * wf * mods["hi_moves"] * noise(0.15)))
                dist = prof["distance"] * wf * noise(0.10) * (0.85 + 0.15 * mods["hi_moves"])
                vmax = p.move * mods["move_speed"] * prof["vmax"] * rl.normal(1, 0.015)
                rpe = float(np.clip(prof["rpe"] + mods["rpe_add"] + rl.normal(0, 0.5), 1, 10))
                serve_sp = ball[st_types == "serve"]
                load.append(_load_row(p.pid, row, "training", dur, dur * 0.7, len(st_types), n_serve, hi, dist, vmax,
                                      rpe, float(serve_sp.mean()) if len(serve_sp) else np.nan))
                load_rel, serve_rel = rpe * dur / 520.0, n_serve / 90.0 if prof["serves"] else 0.3
            st.insert(0, "stroke_id", [f"{sid}-{p.pid}-K{i:04d}" for i in range(len(st))])
            stroke_n += len(st)
            strokes.append(st)
            thermal += session_thermal(p.pid, sid, row.date, day, load_rel, serve_rel, mods,
                                       child_rng(seed, "thermal", p.pid, sid))
            if sid in full_res:
                windows += _windows(st, seed, cfg)

    sessions = []
    for row in cal[cal["session_id"] != ""].itertuples():
        if row.label == "match":
            dur = float(np.mean([m["duration_min"] for m in matches if m["session_id"] == row.session_id]))
        else:
            dur = float(TRAINING[row.label]["duration"])
        sessions.append({"session_id": row.session_id, "date": row.date, "day_index": int(row.day_index),
                         "type": "match" if row.label == "match" else "training", "label": row.label,
                         "duration_min": round(dur, 1), "has_full_res": row.session_id in full_res, "provenance": SIM})

    tracking = pd.concat(tracks, ignore_index=True) if tracks else pd.DataFrame()
    out = {
        "players": pd.DataFrame(players),
        "opponents": pd.DataFrame(opps),
        "sessions": pd.DataFrame(sessions),
        "matches": pd.DataFrame(matches),
        "points": pd.DataFrame(points),
        "shots": pd.DataFrame(shots),
        "tracking": tracking,
        "strokes": pd.concat(strokes, ignore_index=True),
        "imu_windows": pd.concat(windows, ignore_index=True) if windows else pd.DataFrame(),
        "thermal": pd.DataFrame(thermal),
        "load_history": pd.DataFrame(load),
        "scenario_log": pd.DataFrame(spec.log_rows(cfg.reference_date),
                                     columns=["scenario_id", "player_id", "parameters", "applied_at", "provenance"]),
        "fusion_demo": _fusion_demo(seed),
    }
    out["meta"] = pd.DataFrame([{"seed": seed, "scenario": scenario, "format": fmt,
                                 "targets": ",".join(sorted(spec.targets())), "match_session_id": sel_match,
                                 "reference_date": cfg.reference_date, "history_days": cfg.history_days,
                                 "tracking_hz": cfg.tracking_hz, "imu_rate_hz": cfg.imu_rate_hz}])
    return out


def _load_row(pid, row, stype, dur, court, strokes, serves, hi, dist, vmax, rpe, serve_speed) -> dict:
    return {"player_id": pid, "date": row.date, "day_index": int(row.day_index), "session_id": row.session_id,
            "session_type": stype, "label": row.label, "duration_min": round(float(dur), 1),
            "court_time_min": round(float(court), 1), "strokes": int(strokes), "serves": int(serves),
            "high_intensity_moves": int(hi), "distance_m": round(float(dist), 1), "max_speed_ms": round(float(vmax), 2),
            "rpe_sim": round(float(rpe), 1), "srpe_load": round(float(rpe) * float(dur), 1),
            "serve_speed_mean_kmh": round(float(serve_speed), 1) if np.isfinite(serve_speed) else np.nan,
            "provenance": SIM}


def _features(p, sq: pd.DataFrame, mods: dict, rng, sid: str) -> pd.DataFrame:
    sq = sq.reset_index(drop=True)
    feats = {c: np.full(len(sq), np.nan) for c in FEATURE_COLS}
    for stroke in ("serve", "forehand", "backhand", "volley", "smash"):
        idx = np.flatnonzero(sq["stroke"].to_numpy() == stroke)
        if len(idx) == 0:
            continue
        f = stroke_features(p, stroke, sq["speed"].to_numpy()[idx], sq["fatigue"].to_numpy()[idx], mods, rng)
        for c in FEATURE_COLS:
            feats[c][idx] = f[c]
    out = pd.DataFrame({"session_id": sid, "player_id": p.pid, "t": np.round(sq["t"].to_numpy(dtype=float), 2),
                        "stroke": sq["stroke"].to_numpy(), "shot_id": sq["shot_id"].to_numpy(),
                        "set_no": sq["set_no"].to_numpy(dtype=int)})
    for c in FEATURE_COLS:
        out[c] = feats[c]
    out["fatigue_state"] = np.round(sq["fatigue"].to_numpy(dtype=float), 3)
    out["provenance"] = SIM
    return out


def _windows(st: pd.DataFrame, seed: int, cfg) -> list[pd.DataFrame]:
    frames = []
    for stroke, g in st.groupby("stroke", sort=True):
        k = min(len(g), cfg.imu_windows_per_stroke_type)
        pick = g.iloc[np.unique(np.linspace(0, len(g) - 1, k).round().astype(int))]
        for r in pick.itertuples():
            f = {c: getattr(r, c) for c in FEATURE_COLS}
            w = synthesize_window(stroke, f, child_rng(seed, "imuwin", r.stroke_id), cfg.imu_rate_hz, cfg.imu_window_half_s)
            df = pd.DataFrame({k2: np.round(v, 4) for k2, v in w.items()})
            df.insert(0, "sample", np.arange(len(df)))
            df.insert(0, "stroke_id", r.stroke_id)
            df["provenance"] = SIM
            frames.append(df)
    return frames


def _fusion_demo(seed: int, duration_s: float = 90.0, hz: int = 10) -> pd.DataFrame:
    """A continuous baseline-rally drill for one player: ground truth, wearable (UWB / GNSS-like) and video tracks.
    The video clock is offset by a fixed lag and has dropouts (occlusion)."""
    r = child_rng(seed, "fusion")
    t_keys = np.cumsum(np.r_[0, r.uniform(1.0, 1.5, int(duration_s))])
    t_keys = t_keys[t_keys <= duration_s + 2]
    xk = 5.485 + np.where(np.arange(len(t_keys)) % 2 == 0, -1, 1) * r.uniform(1.0, 3.6, len(t_keys))
    yk = r.uniform(-2.0, 0.5, len(t_keys))
    t = np.arange(0, duration_s, 1 / hz)
    kern = np.array([1, 2, 3, 4, 3, 2, 1], dtype=float) / 16
    x = np.convolve(np.pad(np.interp(t, t_keys, xk), 3, mode="edge"), kern, mode="valid")
    y = np.convolve(np.pad(np.interp(t, t_keys, yk), 3, mode="edge"), kern, mode="valid")
    drift = np.cumsum(r.normal(0, 0.01, (len(t), 2)), axis=0)
    wear = np.c_[x, y] + r.normal(0, 0.30, (len(t), 2)) + drift
    lag = 0.6
    vid = np.c_[x, y] + r.normal(0, 0.18, (len(t), 2))
    drop = r.random(len(t)) < 0.08
    vid[drop] = np.nan
    return pd.DataFrame({"player_id": "P01", "t": np.round(t, 2), "truth_x": np.round(x, 3), "truth_y": np.round(y, 3),
                         "wear_x": np.round(wear[:, 0], 3), "wear_y": np.round(wear[:, 1], 3),
                         "video_t": np.round(t + lag, 2), "video_x": np.round(vid[:, 0], 3),
                         "video_y": np.round(vid[:, 1], 3), "provenance": SIM})
