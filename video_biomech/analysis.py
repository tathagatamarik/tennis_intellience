"""Tennis movement analyses from 2D pose: serve and groundstroke.

Each movement defines: camera advice, a demo generator (simulated pose), event detection, metrics, and rules
(reference band + coaching cue + drill). Bands are approximate coaching ranges for club and junior players, chosen
to start a conversation with a coach; adjust them in RULES for your squad.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from video_biomech import demo_motion as dm
from video_biomech.findings import Finding, Rule, evaluate
from video_biomech.kinematics import conf_at, nan_argmax

SIDE_LABEL = "Hitting hand"
CHARTS = {"serve": ["knee_flex_l", "knee_flex_r", "elbow_flex_{s}", "trunk_lean"],
          "groundstroke": ["shoulder_rot", "hip_rot", "shoulder_hip_sep", "shoulder_elev_{f}"]}
SPORT = "tennis"

RULES: dict[str, Rule] = {
    "serve_knee_trophy": Rule(
        "serve_knee_trophy", "Knee bend in the trophy position", "deg", 25, 80,
        cue_low="Sit lower into the trophy position so the legs, not the arm, start the upward drive.",
        cue_high="Very deep knee bend; check that the player can still extend fully and on time.",
        drill_low="Trophy-position holds (3 s) then explode up; 3 x 8 shadow serves with a medicine-ball toss first.",
        drill_high="Rhythm serves at 70 % with a shorter, quicker knee bend.",
        why="Leg drive starts the kinetic chain; little knee bend is linked in research to the arm doing more of the "
            "work and higher loading at the shoulder and elbow."),
    "serve_contact_height": Rule(
        "serve_contact_height", "Hitting-hand height at contact", "body heights", 1.12, None,
        cue_low="Reach up to the ball: full extension of legs, trunk and arm at contact.",
        drill_low="Toss-and-catch at full reach, then serves to a high target ('hit the top of the fence').",
        why="A higher contact point opens the court angle over the net and is a sign of a complete upward chain."),
    "serve_elbow_contact": Rule(
        "serve_elbow_contact", "Elbow bend at contact", "deg", None, 30,
        cue_high="The hitting arm is still bent at contact; let the elbow extend fully as you swing up.",
        drill_high="Throwing drills (overhead ball or towel throws) and slow serves focusing on a straight arm at contact.",
        why="Contact with a bent arm usually means the swing ended early or the toss drifted too low or too far back."),
    "serve_trunk_contact": Rule(
        "serve_trunk_contact", "Trunk lean at contact", "deg", 5, 30,
        cue_low="Upright or leaning back at contact; let the hips move forward into the court.",
        cue_high="Folding forward before contact; stay tall until the ball has left the strings.",
        drill_low="Serve from the knees-to-standing progression; toss slightly into the court.",
        drill_high="Serve-and-freeze drill: hold the contact position for a second after hitting.",
        why="Trunk position at contact controls the racket path and how load is shared between back and shoulder.",
        view="side"),
    "serve_rhythm": Rule("serve_rhythm", "Trophy to contact time", "s", None, None,
                         why="Rhythm indicator for tracking over time; compare against the player's own good serves."),
    "serve_wrist_speed": Rule("serve_wrist_speed", "Peak hitting-hand speed", "m/s", None, None,
                              why="Frame-rate limited; filming at 60 fps or more gives better values. Track the trend."),
    "gs_separation": Rule(
        "gs_separation", "Shoulder-hip separation in the backswing", "deg", 20, None,
        cue_low="The shoulders turn with the hips as one block; turn the shoulders further than the hips.",
        drill_low="Unit-turn shadow swings with a racket across the shoulders; medicine-ball side throws.",
        why="Separation stores energy in the trunk and lets the hips lead the swing.", view="behind"),
    "gs_base": Rule(
        "gs_base", "Lowering of the base into the shot", "body heights", 0.03, None,
        cue_low="Standing tall through the shot; bend the knees to load before swinging.",
        drill_low="Load-and-hit drill: feed, split step, sit into a wide base, then hit; 3 x 10 balls.",
        why="Loading the legs gives a stable base and lets the ground force feed into hip rotation.", view="behind"),
    "gs_free_arm": Rule(
        "gs_free_arm", "Non-hitting arm raised during the turn", "deg", 40, None,
        cue_low="The free arm stays by the body; extend it across to help the shoulder turn and balance.",
        drill_low="Catch-the-ball forehand drill: point to the incoming ball with the free hand.",
        why="The free arm helps the shoulder turn and controls the timing of the uncoil.", view="behind"),
    "gs_wrist_speed": Rule("gs_wrist_speed", "Peak hitting-hand speed", "m/s", None, None,
                           why="Frame-rate limited estimate. Use it to compare sessions of the same player."),
}


@dataclass
class Movement:
    key: str
    label: str
    camera: str
    demo: Callable[[str, float], pd.DataFrame]
    analyze: Callable[[pd.DataFrame, pd.DataFrame, str], tuple[list[Finding], dict]]


def _side_pick(kin: pd.DataFrame, side: str) -> str:
    return "r" if side == "right" else "l"


# ---------------------------------------------------------------- serve
def demo_serve(quality: str = "good", fps: float = 30.0) -> pd.DataFrame:
    g = quality == "good"
    K, E, L, J = (60, 12, 15, 0.06) if g else (12, 45, 38, 0.01)
    t = np.arange(0, 2.2, 1 / fps)
    r = lambda k: dm.ramp(t, k)  # noqa: E731
    knee = r([(0, 5), (0.6, 8), (1.15, K), (1.3, K * 0.9), (1.5, 3), (2.2, 15)])
    p = {
        "knee_l": knee, "knee_r": knee * 1.05, "hip_l": knee * 0.5, "hip_r": knee * 0.45 - 4,
        "lean": r([(0, 0), (1.15, -10), (1.5, L), (2.2, 35)]),
        "sh_r": r([(0, 20), (0.9, 60), (1.15, 110), (1.3, 150), (1.5, 180 - L), (2.2, 40)]),
        "el_r": r([(0, 10), (1.15, 95), (1.3, 110), (1.5, E), (2.2, 30)]),
        "sh_l": r([(0, 15), (0.6, 30), (1.0, 165), (1.3, 150), (1.5, 60), (2.2, 20)]),
        "el_l": np.full(len(t), 10.0),
        "lift": r([(0, 0), (1.3, 0), (1.5, J), (1.75, 0)]),
    }
    return dm.side(t, p)


def analyze_serve(table: pd.DataFrame, kin: pd.DataFrame, side: str) -> tuple[list[Finding], dict]:
    s = _side_pick(kin, side)
    fps = kin.attrs.get("fps", 30.0)
    contact = nan_argmax(kin[f"{s}_wrist_h"])
    if contact is None:
        return [], {}
    lo = max(0, contact - int(1.0 * fps))
    knees = (kin["knee_flex_l"] + kin["knee_flex_r"]) / 2
    trophy = lo + (nan_argmax(knees.iloc[lo:contact + 1]) or 0)
    legs = ["l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
    arm = [f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"]
    stature = kin.attrs.get("stature_m")
    speed_col = f"{s}_wrist_speed_ms" if stature else f"{s}_wrist_speed_bh"
    w = kin[speed_col].iloc[max(0, contact - int(0.3 * fps)):contact + int(0.15 * fps) + 1]
    out = [
        evaluate(RULES["serve_knee_trophy"], knees.iloc[trophy], conf_at(table, trophy, legs), trophy),
        evaluate(RULES["serve_contact_height"], kin[f"{s}_wrist_h"].iloc[contact], conf_at(table, contact, arm + legs),
                 contact),
        evaluate(RULES["serve_elbow_contact"], kin[f"elbow_flex_{s}"].iloc[contact], conf_at(table, contact, arm),
                 contact),
        evaluate(RULES["serve_trunk_contact"], kin["trunk_lean"].iloc[contact],
                 conf_at(table, contact, ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]), contact),
        evaluate(RULES["serve_rhythm"], (contact - trophy) / fps, conf_at(table, contact, arm), contact),
    ]
    sp = evaluate(RULES["serve_wrist_speed"], float(np.nanmax(w)) if len(w) else np.nan, conf_at(table, contact, arm),
                  contact)
    if not stature:
        sp.unit, sp.label = "body heights/s", sp.label + " (enter height for m/s)"
    out.append(sp)
    return out, {"Trophy position": trophy, "Contact": contact}


# ---------------------------------------------------------------- groundstroke
def demo_groundstroke(quality: str = "good", fps: float = 30.0) -> pd.DataFrame:
    g = quality == "good"
    S, K, A = (85, 50, 60) if g else (50, 10, 15)
    t = np.arange(0, 1.6, 1 / fps)
    r = lambda k: dm.ramp(t, k)  # noqa: E731
    knee = r([(0, 10), (0.6, K), (0.95, K), (1.2, 10)])
    p = {
        "knee_l": knee, "knee_r": knee, "inward_l": np.zeros(len(t)), "inward_r": np.zeros(len(t)),
        "rot_hip": r([(0, 0), (0.6, 45), (0.9, 45), (1.05, 10), (1.6, 0)]),
        "rot_sh": r([(0, 0), (0.6, S), (0.9, S), (1.05, 15), (1.6, 0)]),
        "abd_l": r([(0, 12), (0.6, A), (0.9, A), (1.1, 25), (1.6, 12)]),
        "abd_r": np.full(len(t), 20.0),
        "wrist_r_x": r([(0, -0.25), (0.6, -0.55), (0.9, -0.6), (1.0, 0.05), (1.1, 0.45), (1.6, 0.3)]),
        "wrist_r_y": r([(0, 0.9), (0.9, 0.85), (1.0, 0.8), (1.1, 0.95), (1.6, 1.3)]),
    }
    return dm.front(t, p)


def analyze_groundstroke(table: pd.DataFrame, kin: pd.DataFrame, side: str) -> tuple[list[Finding], dict]:
    s = _side_pick(kin, side)
    free = "l" if s == "r" else "r"
    fps = kin.attrs.get("fps", 30.0)
    stature = kin.attrs.get("stature_m")
    speed_col = f"{s}_wrist_speed_ms" if stature else f"{s}_wrist_speed_bh"
    contact = nan_argmax(kin[speed_col])
    if contact is None:
        return [], {}
    lo = max(0, contact - int(0.7 * fps))
    sep_win = kin["shoulder_hip_sep"].iloc[lo:contact + 1]
    coil = lo + (nan_argmax(sep_win) or 0)
    standing = float(np.nanpercentile(kin["hip_h"], 90))
    base_drop = standing - float(np.nanmin(kin["hip_h"].iloc[lo:contact + 1]))
    trunk = ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]
    out = [
        evaluate(RULES["gs_separation"], sep_win.max(), conf_at(table, coil, trunk), coil),
        evaluate(RULES["gs_base"], base_drop, conf_at(table, contact, ["l_hip", "r_hip", "l_ankle", "r_ankle"]),
                 contact),
        evaluate(RULES["gs_free_arm"], kin[f"shoulder_elev_{free}"].iloc[coil],
                 conf_at(table, coil, [f"{free}_shoulder", f"{free}_elbow", f"{free}_hip"]), coil),
    ]
    sp = evaluate(RULES["gs_wrist_speed"], kin[speed_col].iloc[contact], conf_at(table, contact, [f"{s}_wrist"]),
                  contact)
    if not stature:
        sp.unit, sp.label = "body heights/s", sp.label + " (enter height for m/s)"
    out.append(sp)
    return out, {"Maximum coil": coil, "Contact (peak hand speed)": contact}


MOVEMENTS: dict[str, Movement] = {
    "serve": Movement("serve", "Serve", "Side-on camera at hip height, 4-6 m from the server, whole body and the toss "
                      "in frame. 60 fps if the phone allows.", demo_serve, analyze_serve),
    "groundstroke": Movement("groundstroke", "Forehand / backhand groundstroke",
                             "Camera behind the baseline, centred on the player, at hip height. One stroke per clip "
                             "works best.", demo_groundstroke, analyze_groundstroke),
}
