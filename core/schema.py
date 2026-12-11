"""Canonical data schema: court geometry, enums, column specs.

Court frame (metres): x across the court (0 .. 10.97, doubles sidelines; singles sidelines at 1.37 and 9.60),
y along the court (0 .. 23.77). All positions are stored *normalised*: the squad player's baseline is y = 0 and
the opponent's baseline is y = 23.77, whatever end they actually played from. Players may stand outside the lines.
"""
from __future__ import annotations

from enum import Enum

COURT_LENGTH = 23.77
COURT_WIDTH = 10.97            # doubles
SINGLES_X0 = 1.37
SINGLES_X1 = 9.60
CENTER_X = COURT_WIDTH / 2     # 5.485
NET_Y = COURT_LENGTH / 2       # 11.885
SERVICE_LINE_OFFSET = 6.40     # service line distance from the net
NEAR_SERVICE_Y = NET_Y - SERVICE_LINE_OFFSET   # 5.485
FAR_SERVICE_Y = NET_Y + SERVICE_LINE_OFFSET    # 18.285


class Provenance(str, Enum):
    SIMULATED = "simulated"
    VIDEO_DERIVED = "video_derived"
    ALGORITHMIC_ESTIMATE = "algorithmic_estimate"
    SENSOR_MEASURED = "sensor_measured"


class MonitoringStatus(str, Enum):
    NORMAL = "Normal monitoring"
    ATTENTION = "Attention required"
    REVIEW = "Sports-science review recommended"


STROKES = ("serve", "forehand", "backhand", "volley", "smash")
GROUNDSTROKES = ("forehand", "backhand")
SERVE_TARGETS = ("wide", "body", "T")
DIRECTIONS = ("cross", "middle", "line")
DEPTHS = ("short", "mid", "deep")
END_TYPES = ("ace", "double_fault", "serve_unreturned", "winner", "forced_error", "unforced_error")
THERMAL_REGIONS = ("shoulder", "elbow", "forearm", "lower_back", "quadriceps", "knee", "calf")
SIDES = ("dominant", "non_dominant")
SESSION_LABELS = ("match", "recovery", "off", "technical", "physical", "serve_tactical", "activation")

# Column specs: name -> kind ("str", "float", "int", "bool", "date").
TABLE_SPECS: dict[str, dict[str, str]] = {
    "players": {
        "player_id": "str", "name": "str", "hand": "str", "backhand": "str", "style": "str", "age": "int",
        "height_cm": "float", "mass_kg": "float", "rating": "float", "serve_speed_kmh": "float",
        "move_speed_ms": "float", "endurance": "float", "baseline_flags": "str", "provenance": "str",
    },
    "opponents": {
        "opponent_id": "str", "name": "str", "hand": "str", "backhand": "str", "style": "str", "rating": "float",
        "provenance": "str",
    },
    "sessions": {
        "session_id": "str", "date": "date", "day_index": "int", "type": "str", "label": "str",
        "duration_min": "float", "has_full_res": "bool", "provenance": "str",
    },
    "matches": {
        "session_id": "str", "player_id": "str", "opponent_id": "str", "surface": "str", "score": "str",
        "won": "bool", "sets_won": "int", "sets_lost": "int", "games_won": "int", "games_lost": "int",
        "n_points": "int", "duration_min": "float", "provenance": "str",
    },
    "points": {
        "point_id": "str", "session_id": "str", "player_id": "str", "set_no": "int", "game_no": "int",
        "point_in_game": "int", "is_tiebreak": "bool", "server": "str", "serve_side": "str", "serve_no": "int",
        "first_serve_in": "bool", "serve_speed_kmh": "float", "serve_target": "str", "rally_length": "int",
        "winner": "str", "end_type": "str", "end_by": "str", "end_stroke": "str", "break_point": "bool",
        "pressure": "bool", "game_score": "str", "set_score": "str", "t_start": "float", "t_end": "float",
        "provenance": "str",
    },
    "shots": {
        "shot_id": "str", "point_id": "str", "session_id": "str", "player_id": "str", "hitter": "str",
        "shot_no": "int", "t": "float", "stroke": "str", "is_return": "bool", "spin": "str", "speed_kmh": "float",
        "spin_rpm": "float", "hit_x": "float", "hit_y": "float", "land_x": "float", "land_y": "float",
        "direction": "str", "depth": "str", "result": "str", "provenance": "str",
    },
    "tracking": {
        "session_id": "str", "player_id": "str", "who": "str", "point_id": "str", "t": "float", "x": "float",
        "y": "float", "speed_ms": "float", "accel_ms2": "float", "dist_m": "float", "provenance": "str",
    },
    "strokes": {
        "stroke_id": "str", "session_id": "str", "player_id": "str", "t": "float", "stroke": "str", "shot_id": "str",
        "set_no": "int", "racket_speed_kmh": "float", "wrist_angvel_dps": "float", "pronation_dps": "float",
        "impact_shock_g": "float", "sweet_spot_proxy": "float", "swing_time_ms": "float", "trunk_rot_dps": "float",
        "sequencing_lag_ms": "float", "knee_drive_g": "float", "fatigue_state": "float", "provenance": "str",
    },
    "imu_windows": {
        "stroke_id": "str", "sample": "int", "t_rel": "float", "ax": "float", "ay": "float", "az": "float",
        "gx": "float", "gy": "float", "gz": "float", "provenance": "str",
    },
    "thermal": {
        "player_id": "str", "session_id": "str", "date": "date", "day_index": "int", "region": "str", "side": "str",
        "pre_c": "float", "post_c": "float", "delta_c": "float", "side_diff_c": "float", "provenance": "str",
    },
    "load_history": {
        "player_id": "str", "date": "date", "day_index": "int", "session_id": "str", "session_type": "str",
        "label": "str", "duration_min": "float", "court_time_min": "float", "strokes": "int", "serves": "int",
        "high_intensity_moves": "int", "distance_m": "float", "max_speed_ms": "float", "rpe_sim": "float",
        "srpe_load": "float", "serve_speed_mean_kmh": "float", "provenance": "str",
    },
    "scenario_log": {
        "scenario_id": "str", "player_id": "str", "parameters": "str", "applied_at": "str", "provenance": "str",
    },
    "fusion_demo": {
        "player_id": "str", "t": "float", "truth_x": "float", "truth_y": "float", "wear_x": "float",
        "wear_y": "float", "video_t": "float", "video_x": "float", "video_y": "float", "provenance": "str",
    },
}

ID_COLUMNS = ("player_id", "session_id", "opponent_id", "point_id", "shot_id", "stroke_id")
