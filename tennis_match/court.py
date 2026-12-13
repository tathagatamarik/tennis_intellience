"""Court calibration for a fixed match camera.

The coach marks four or more court landmarks on one video frame; a homography maps image pixels to court metres.
Court frame (as in core.schema): x across the court (0 .. 10.97 m, doubles sidelines), y along it (0 = near
baseline, the one closest to the camera; 23.77 = far baseline). The net is at y = 11.885.

A homography is exact only for points on the ground. Players' feet and ball bounces are on the ground; a ball in the
air is not, so only bounce positions of the ball are trusted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.schema import CENTER_X, COURT_LENGTH as L, COURT_WIDTH as W, FAR_SERVICE_Y, NEAR_SERVICE_Y, NET_Y, SINGLES_X0, SINGLES_X1


def landmarks() -> dict[str, tuple[float, float]]:
    """Named court points in metres, in an order that goes round the court first."""
    return {
        "Doubles corner: near-left": (0.0, 0.0), "Doubles corner: near-right": (W, 0.0),
        "Doubles corner: far-right": (W, L), "Doubles corner: far-left": (0.0, L),
        "Singles corner: near-left": (SINGLES_X0, 0.0), "Singles corner: near-right": (SINGLES_X1, 0.0),
        "Singles corner: far-right": (SINGLES_X1, L), "Singles corner: far-left": (SINGLES_X0, L),
        "Near service line: left end": (SINGLES_X0, NEAR_SERVICE_Y), "Near service line: right end": (SINGLES_X1, NEAR_SERVICE_Y),
        "Near T (service line x centre line)": (CENTER_X, NEAR_SERVICE_Y),
        "Far service line: left end": (SINGLES_X0, FAR_SERVICE_Y), "Far service line: right end": (SINGLES_X1, FAR_SERVICE_Y),
        "Far T (service line x centre line)": (CENTER_X, FAR_SERVICE_Y),
        "Near centre mark": (CENTER_X, 0.0), "Far centre mark": (CENTER_X, L),
        "Net x left doubles sideline (on the ground)": (0.0, NET_Y), "Net x right doubles sideline (on the ground)": (W, NET_Y),
    }


# Points above the ground. Marking at least one of them lets the app recover the full camera (and so ball heights and
# speeds) reliably; the ground points alone leave the focal length poorly determined.
NET_POINTS: dict[str, tuple[float, float, float]] = {
    "Net top at the centre strap (0.914 m)": (CENTER_X, NET_Y, 0.914),
    "Net post top: left (1.07 m)": (-0.914, NET_Y, 1.07),
    "Net post top: right (1.07 m)": (W + 0.914, NET_Y, 1.07),
}


def line_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    s0, s1 = SINGLES_X0, SINGLES_X1
    return [((0, 0), (W, 0)), ((0, L), (W, L)), ((0, 0), (0, L)), ((W, 0), (W, L)), ((s0, 0), (s0, L)), ((s1, 0), (s1, L)),
            ((s0, NEAR_SERVICE_Y), (s1, NEAR_SERVICE_Y)), ((s0, FAR_SERVICE_Y), (s1, FAR_SERVICE_Y)),
            ((CENTER_X, NEAR_SERVICE_Y), (CENTER_X, FAR_SERVICE_Y)), ((0, NET_Y), (W, NET_Y)),
            ((CENTER_X, 0), (CENTER_X, 0.1)), ((CENTER_X, L), (CENTER_X, L - 0.1))]


@dataclass
class CourtCal:
    H: np.ndarray                      # image -> court
    error_m: float
    points: dict[str, tuple[float, float]]
    net_points: dict = None

    def __post_init__(self):
        self.net_points = dict(self.net_points or {})

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def to_court(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        h = np.c_[uv, np.ones(len(uv))] @ self.H.T
        return h[:, :2] / h[:, 2:3]

    def to_image(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        h = np.c_[xy, np.ones(len(xy))] @ self.H_inv.T
        return h[:, :2] / h[:, 2:3]

    def in_area(self, xy, margin_x: float = 4.0, margin_y: float = 7.0) -> np.ndarray:
        """Inside the playing area including run-off (players often stand well behind the baseline)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (xy[:, 0] > -margin_x) & (xy[:, 0] < W + margin_x) & (xy[:, 1] > -margin_y) & (xy[:, 1] < L + margin_y)


def fit(points: dict[str, tuple[float, float]]) -> CourtCal:
    """Points on the ground give the homography; net-top points (if marked) are kept for the 3D camera."""
    import cv2
    lm = landmarks()
    bad = [k for k in points if k not in lm and k not in NET_POINTS]
    if bad:
        raise ValueError(f"Unknown landmark(s): {', '.join(bad)}")
    net = {k: tuple(v) for k, v in points.items() if k in NET_POINTS}
    points = {k: v for k, v in points.items() if k in lm}
    if len(points) < 4:
        raise ValueError("Mark at least 4 court landmarks (5 or more lets the app check each point).")
    names = list(points)
    px = np.array([points[n] for n in names], float)
    ct = np.array([lm[n] for n in names], float)
    c = ct - ct.mean(0)
    if np.linalg.matrix_rank(c, tol=0.5) < 2:
        raise ValueError("These landmarks lie on one line; add points away from that line.")
    H, _ = cv2.findHomography(px, ct, 0)
    if H is None:
        raise ValueError("The homography could not be computed; check the points.")
    cal = CourtCal(H, 0.0, dict(points), net)
    cal.error_m = float(np.mean(np.linalg.norm(cal.to_court(px) - ct, axis=1)))
    check_geometry(cal)
    return cal


def check_geometry(cal: CourtCal) -> None:
    """With exactly 4 points any labelling fits; these physical checks catch swapped names."""
    corners = np.array([[0, 0, 1], [W, 0, 1], [W, L, 1], [0, L, 1], [W / 2, L / 2, 1]], float)
    w = corners @ cal.H_inv[2]
    if not (np.all(w > 0) or np.all(w < 0)):
        raise ValueError("With these points part of the court would lie behind the camera. A point is probably marked "
                         "in the wrong place or under the wrong name; check the table.")
    c = np.array([[W / 2, L / 2]])
    f0, fx, fy = cal.to_image(c)[0], cal.to_image(c + [1, 0])[0], cal.to_image(c + [0, 1])[0]
    jx, jy = fx - f0, fy - f0
    if jx[0] * (-jy[1]) - jy[0] * (-jx[1]) <= 0:
        raise ValueError("These points give a mirror image of the court: two point names are probably swapped (near "
                         "and far, or left and right). Check the table.")


def residuals(cal: CourtCal) -> dict[str, float]:
    lm = landmarks()
    return {n: float(np.linalg.norm(cal.to_court([uv])[0] - np.array(lm[n]))) for n, uv in cal.points.items()}


def draw_overlay(frame: np.ndarray, cal: CourtCal, colour=(0, 255, 255), thickness: int = 2) -> np.ndarray:
    import cv2
    out = frame.copy()
    h, w = out.shape[:2]
    for a, b in line_segments():
        uv = cal.to_image(np.linspace(a, b, 12))
        ok = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 4 * max(h, w)).all(axis=1)
        pts = uv[ok].round().astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, colour, thickness, cv2.LINE_AA)
    for name, (u, v) in {**cal.points, **cal.net_points}.items():
        cv2.circle(out, (int(u), int(v)), 6, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def to_json(cal: CourtCal, video: str = "", frame_size=None) -> str:
    import json
    return json.dumps({"video": video, "frame_size": list(frame_size) if frame_size else None,
                       "points": {k: [float(v[0]), float(v[1])] for k, v in {**cal.points, **cal.net_points}.items()}}, indent=2)


def from_json(text: str) -> tuple[CourtCal, dict]:
    import json
    d = json.loads(text)
    return fit({k: tuple(v) for k, v in d["points"].items()}), d
