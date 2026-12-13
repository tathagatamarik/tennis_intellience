"""One call from detections to the full match analysis."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tennis_match import ball3d as B3, insights as INS, players as PL, points as PT, stats as ST
from tennis_match.court import CourtCal

DISCLAIMER = ("Estimates from one fixed camera. Bounce positions come from the court calibration and are typically "
              "within 10-30 cm; heights and speeds of the ball in the air are rougher (air drag and spin are not "
              "modelled); a ball hidden by a player or blurred is missed, and missing shots are filled in from the "
              "rally pattern (marked 'inferred'). Close calls are not decided. Accuracy figures come from a "
              "synthetic match and are upper bounds; real footage has not been tested yet. Players should know "
              "they are filmed (consent).")


@dataclass
class MatchResult:
    cam_note: str
    fps: float
    duration_s: float
    path: pd.DataFrame
    events: pd.DataFrame
    tracks: pd.DataFrame
    shots: pd.DataFrame
    points: pd.DataFrame
    stats: pd.DataFrame
    insights: list
    names: dict
    ids: dict
    quality: dict
    between_s: float
    extra: dict = field(default_factory=dict)


def apply_point_edits(points: pd.DataFrame, edits: pd.DataFrame | None) -> pd.DataFrame:
    """Coach corrections: winner and ending per point number."""
    if edits is None or edits.empty:
        return points
    p = points.copy()
    e = edits.set_index("point")
    for col in ("winner", "how"):
        if col in e:
            m = p["point"].map(e[col])
            p[col] = np.where(m.notna() & (m.astype(str) != ""), m, p[col])
    p.loc[p["point"].isin(e.index), "confidence"] = "coach"
    return p


def analyse(det: pd.DataFrame, cal: CourtCal, frame_size: tuple[int, int], fps: float, names: dict | None = None,
            point_edits: pd.DataFrame | None = None, cfg: B3.BallConfig | None = None) -> MatchResult:
    names = names or {"A": "Player A", "B": "Player B"}
    cfg = cfg or B3.BallConfig()
    cam, note = B3.camera_from_calibration(cal, frame_size)
    frames = np.sort(det["frame"].unique()) if len(det) else np.array([], int)
    n_frames = int(frames.max() - frames.min() + 1) if len(frames) else 0
    people = det[det["cls"] == 0]
    cand = det[det["cls"] == 32].copy()
    cand["r"] = (cand["x2"] - cand["x1"]) / 2
    path = B3.link(B3.remove_static(cand, n_frames, cfg), cfg)
    segs = B3.segments(path, cam, cfg)
    ev = B3.events(segs, path, cam, cal)
    all_frames = np.arange(frames.min(), frames.max() + 1) if len(frames) else frames
    tracks = PL.track_players(people, all_frames, fps)
    shots, points = PT.build(ev, path, tracks, fps, cam)
    att_of_frame = {}
    for a, (w0, w1) in enumerate(PT.windows(path)):
        for f in range(int(w0 * fps), int(w1 * fps) + 1):
            att_of_frame[f] = a
    ids = PL.identities(tracks, pd.Series(att_of_frame, dtype=float))
    tracks["attempt"] = tracks["frame"].map(att_of_frame)
    shots, points = ST.enrich(shots, points, ids, names)
    points = apply_point_edits(points, point_edits)
    stats = ST.player_stats(shots, points, tracks, ids, names, fps)
    in_play = sum(int((w1 - w0) * fps) + 1 for w0, w1 in PT.windows(path))
    quality = {"ball_seen_pct": 100 * len(path[path["frame"].isin(list(att_of_frame))]) / max(in_play, 1),
               "inferred_shots_pct": float(100 * shots["inferred"].mean()) if len(shots) else np.nan,
               "unclear_points_pct": float(100 * (points["how"] == "unclear").mean()) if len(points) else np.nan,
               "close_calls": int((shots["call"] == "close").sum()) if len(shots) else 0}
    between = ST.between_points(points)
    ins = INS.build(stats, points, shots, quality, between)
    return MatchResult(note, fps, n_frames / fps if fps else 0.0, path, ev, tracks, shots, points, stats, ins, names,
                       ids, quality, between)
