"""Ball in 3D from one fixed camera.

1. Camera: the court calibration (a homography of the ground) gives the full camera, assuming square pixels and the
   image centre as principal point (true for almost all cameras and phones): focal length from the two orthogonal
   court axes, then rotation and position (Zhang's single-plane method).
2. Ball path: candidates are linked in the image; balls lying still (spare balls on the court, a white spot) are
   removed because they do not move.
3. Flight segments: between two contacts (racket or ground) a ball moves under gravity, so its 3D path is a parabola
   with known downward acceleration. Gravity fixes the scale, so one camera is enough to fit each segment by linear
   least squares. A segment ends when new image points stop fitting.
4. Events: where two segments meet, a ball that reaches the ground and keeps going the same way along the court
   bounced; a ball whose direction along the court reverses was hit.

Limits: air drag and spin bend real paths (more for fast, heavily spun shots), so fitted heights and speeds are
approximate; segments far from the camera are less certain; a ball hidden behind a player or blurred into a streak
is not seen. Line calls closer than about 10 cm are left undecided.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.schema import COURT_LENGTH as L, COURT_WIDTH as W, NET_Y

G = 9.81


# -- camera ------------------------------------------------------------------------------------------------------------
@dataclass
class Camera3D:
    P: np.ndarray            # 3x4, court metres (x, y, z up) -> image pixels
    f: float
    C: np.ndarray            # camera centre in court metres

    def project(self, X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, 3)
        h = np.c_[X, np.ones(len(X))] @ self.P.T
        return h[:, :2] / h[:, 2:3]


def camera_from_homography(H_img_from_court: np.ndarray, image_size: tuple[int, int]) -> Camera3D:
    """H maps court (x, y, 1) to image (u, v, 1). image_size = (width, height)."""
    w, h = image_size
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    Hc = T @ np.asarray(H_img_from_court, float)            # principal point at the origin
    h1, h2, h3 = Hc[:, 0], Hc[:, 1], Hc[:, 2]
    est = []
    if abs(h1[2] * h2[2]) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
        if f2 > 0:
            est.append(f2)
    den = h1[2] ** 2 - h2[2] ** 2
    if abs(den) > 1e-12:
        f2 = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / den
        if f2 > 0:
            est.append(f2)
    f = float(np.sqrt(np.median(est))) if est else float(max(w, h))
    Ki = np.diag([1 / f, 1 / f, 1.0])
    r1, r2, t = Ki @ h1, Ki @ h2, Ki @ h3
    lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
    r1, r2, t = r1 * lam, r2 * lam, t * lam
    if t[2] < 0:                                            # court must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    P = K @ np.c_[R, t]
    C = -R.T @ t
    if C[2] < 0:                                            # z must point up (camera above the court)
        R = R @ np.diag([1, 1, -1.0])
        P = K @ np.c_[R, t]
        C = -R.T @ t
    return Camera3D(P, f, C)


def _pose_from_h(H_img_from_court, K):
    """Rotation and translation of the camera for a given K from the ground homography."""
    M = np.linalg.inv(K) @ H_img_from_court
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt, t


def camera_from_calibration(cal, image_size: tuple[int, int]) -> tuple[Camera3D, str]:
    """Full camera from the marked court points. Returns (camera, quality note).

    With at least one net-top point the focal length is found by searching for the camera that best reprojects all
    marked points (ground and net), then refining it; without one, the ground-only estimate is used and marked as
    unreliable for heights and speeds."""
    import cv2
    from tennis_match.court import NET_POINTS, landmarks
    w, h = image_size
    lm = landmarks()
    obj = [(*lm[n], 0.0) for n in cal.points] + [NET_POINTS[n] for n in cal.net_points]
    img = list(cal.points.values()) + list(cal.net_points.values())
    obj, img = np.array(obj, np.float64), np.array(img, np.float64)
    if not cal.net_points:
        return camera_from_homography(np.linalg.inv(cal.H), image_size), ("no net-top point marked: ball heights and "
                                                                          "speeds are rough")

    Hi = np.linalg.inv(cal.H)

    def solve(f):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        R0, t0 = _pose_from_h(Hi, K)
        rv0, _ = cv2.Rodrigues(R0)
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv0.copy(), t0.reshape(3, 1).copy(), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return np.inf, None
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        return float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1)))), (K, rv, tv)

    fs = np.geomspace(0.3 * max(w, h), 5 * max(w, h), 80)
    errs = [solve(f)[0] for f in fs]
    k = int(np.argmin(errs))
    lo, hi = fs[max(k - 1, 0)], fs[min(k + 1, len(fs) - 1)]
    for _ in range(40):                                     # golden-section refinement
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if solve(a)[0] < solve(b)[0]:
            hi = b
        else:
            lo = a
    f = (lo + hi) / 2
    err, (K, rv, tv) = solve(f)
    R, _ = cv2.Rodrigues(rv)
    P = K @ np.c_[R, tv.reshape(3)]
    return Camera3D(P, float(f), (-R.T @ tv).reshape(3)), f"camera fitted to {len(obj)} points, {err:.1f} px"


# -- linking image candidates ------------------------------------------------------------------------------------------
@dataclass
class BallConfig:
    static_px: float = 6.0          # candidates within this of a spot occupied in many frames are still balls
    static_share: float = 0.08
    gate_px: float = 45.0           # extra search radius around the predicted position
    max_gap: int = 4                # frames a path may skip
    min_len: int = 5                # shortest path kept (frames)
    fit_px: float = 4.5             # a point fits a flight segment if within this many pixels
    min_seg: int = 5                # fewest points in a flight segment


def remove_static(cand: pd.DataFrame, n_frames: int, cfg: BallConfig) -> pd.DataFrame:
    """Drop candidates at spots that have a ball candidate in many frames (balls lying on the ground, logos)."""
    if cand.empty:
        return cand
    cell = (cand["u"] // cfg.static_px).astype(int).astype(str) + "_" + (cand["v"] // cfg.static_px).astype(int).astype(str)
    share = cand.groupby(cell)["frame"].nunique() / max(n_frames, 1)
    busy = set(share[share > cfg.static_share].index)
    if not busy:
        return cand
    # also the 8 neighbouring cells of a busy cell
    near = set()
    for c in busy:
        a, b = map(int, c.split("_"))
        near |= {f"{a + i}_{b + j}" for i in (-1, 0, 1) for j in (-1, 0, 1)}
    return cand[~cell.isin(near)]


def link(cand: pd.DataFrame, cfg: BallConfig) -> pd.DataFrame:
    """Greedy linking with constant-velocity prediction. Returns one row per kept frame: frame, t, u, v, r, path."""
    if cand.empty:
        return pd.DataFrame(columns=["frame", "t", "u", "v", "r", "path"])
    tracks, done = [], []
    for f, g in cand.sort_values(["frame", "conf"], ascending=[True, False]).groupby("frame", sort=True):
        pts = g[["u", "v", "r", "t"]].to_numpy(float)
        used = np.zeros(len(pts), bool)
        alive = []
        for tr in tracks:
            gap = f - tr[-1][0]
            if gap > cfg.max_gap + 1:
                done.append(tr)
                continue
            if len(tr) >= 2:
                (f1, u1, v1, *_), (f0, u0, v0, *_) = tr[-1], tr[-2]
                du, dv = (u1 - u0) / (f1 - f0), (v1 - v0) / (f1 - f0)
            else:
                du = dv = 0.0
            pu, pv = tr[-1][1] + du * gap, tr[-1][2] + dv * gap
            gate = cfg.gate_px * gap + (0.6 * np.hypot(du, dv) * gap if len(tr) >= 2 else 60.0 * gap)
            d = np.hypot(pts[:, 0] - pu, pts[:, 1] - pv)
            d[used] = np.inf
            j = int(np.argmin(d)) if len(d) else -1
            if j >= 0 and d[j] <= gate:
                used[j] = True
                tr.append((f, *pts[j]))
            alive.append(tr)
        for j in np.flatnonzero(~used):
            alive.append([(f, *pts[j])])
        tracks = alive
    done += tracks
    rows = []
    for k, tr in enumerate([t for t in done if len(t) >= cfg.min_len]):
        for f, u, v, r, t in tr:
            rows.append((int(f), t, u, v, r, k))
    out = pd.DataFrame(rows, columns=["frame", "t", "u", "v", "r", "path"])
    if out.empty:
        return out
    # one point per frame: prefer the longer path
    out["len"] = out.groupby("path")["frame"].transform("size")
    out = out.sort_values(["frame", "len"], ascending=[True, False]).drop_duplicates("frame")
    return out.drop(columns="len").reset_index(drop=True)


# -- flight segments ---------------------------------------------------------------------------------------------------
Z_PRIOR = (1.0, 1.2, 1.5)   # start height prior: mean (m), sd (m), weight in pixel units per sd


def _fit(cam: Camera3D, t, u, v, w=None, prior=Z_PRIOR):
    """Least-squares parabola: X(t) = p0 + v0 t - [0, 0, g t^2 / 2]. Returns (theta[6], pixel residuals).

    A weak prior on the starting height (racket height) resolves the one direction a short single-camera fit
    cannot see well: sliding the whole flight along the camera's line of sight."""
    P = cam.P
    a_u = P[0] - u[:, None] * P[2]
    a_v = P[1] - v[:, None] * P[2]
    rows, rhs = [], []
    gz = -0.5 * G * t ** 2
    for a in (a_u, a_v):
        rows.append(np.c_[a[:, :3], a[:, :3] * t[:, None]])
        rhs.append(-(a[:, 2] * gz + a[:, 3]))
    A, b = np.vstack(rows), np.concatenate(rhs)
    if w is not None:
        ww = np.concatenate([w, w])
        A, b = A * ww[:, None], b * ww
    if prior is not None and w is not None:
        mz, sz, k = prior
        row = np.zeros(6); row[2] = k / sz
        A, b = np.vstack([A, row]), np.r_[b, k * mz / sz]
    theta, *_ = np.linalg.lstsq(A, b, rcond=None)
    X = theta[:3] + theta[3:] * t[:, None] + np.c_[np.zeros_like(t), np.zeros_like(t), gz]
    uv = cam.project(X)
    res = np.hypot(uv[:, 0] - u, uv[:, 1] - v)
    return theta, res, X


def fit_segment(cam: Camera3D, t, u, v, prior=Z_PRIOR):
    theta, res, X = _fit(cam, t, u, v, prior=None)
    for _ in range(2):
        depth = np.c_[X, np.ones(len(X))] @ cam.P[2]
        theta, res, X = _fit(cam, t, u, v, w=cam.f / np.maximum(np.abs(depth), 1e-3), prior=prior)
    return theta, res


@dataclass
class Segment:
    i0: int
    i1: int                 # inclusive indices into the path
    t0: float               # time origin of theta
    theta: np.ndarray       # p0 (3), v0 (3) at t0
    rms: float

    def pos(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float)) - self.t0
        X = self.theta[:3] + self.theta[3:] * t[:, None]
        X[:, 2] -= 0.5 * G * t ** 2
        return X

    def vel(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float)) - self.t0
        V = np.repeat(self.theta[3:][None], len(t), 0)
        V[:, 2] -= G * t
        return V


def plausible(theta: np.ndarray, duration: float) -> bool:
    """A tennis ball in flight: below 75 m/s, between the ground and 6 m high, over or near the court."""
    seg = Segment(0, 0, 0.0, theta, 0.0)
    tt = np.linspace(0, duration, 5)
    X = seg.pos(tt)
    sp = np.linalg.norm(seg.vel(tt), axis=1)
    return bool(sp.max() <= 75 and X[:, 2].min() >= -0.4 and X[:, 2].max() <= 6.0
                and X[:, 0].min() >= -8 and X[:, 0].max() <= W + 8 and X[:, 1].min() >= -14 and X[:, 1].max() <= L + 14)


def segments(path: pd.DataFrame, cam: Camera3D, cfg: BallConfig, max_gap_s: float = 0.35) -> list[Segment]:
    """Split the ball path into gravity-only flight segments by growing each one while new points still fit."""
    t, u, v = (path[c].to_numpy(float) for c in ("t", "u", "v"))
    n, out, i = len(t), [], 0
    while i + cfg.min_seg <= n:
        j = i + cfg.min_seg - 1
        if t[j] - t[i] > max_gap_s * cfg.min_seg or np.any(np.diff(t[i:j + 1]) > max_gap_s):
            i += 1
            continue
        theta, res = fit_segment(cam, t[i:j + 1] - t[i], u[i:j + 1], v[i:j + 1])
        if res.max() > cfg.fit_px or not plausible(theta, t[j] - t[i]):
            i += 1
            continue
        bad = 0
        while j + 1 < n and t[j + 1] - t[j] <= max_gap_s:
            th2, res2 = fit_segment(cam, t[i:j + 2] - t[i], u[i:j + 2], v[i:j + 2])
            if res2[-1] <= cfg.fit_px and np.median(res2) <= 2.0 and plausible(th2, t[j + 1] - t[i]):
                theta, res, j, bad = th2, res2, j + 1, 0
            else:
                break
        out.append(Segment(i, j, t[i], theta, float(np.sqrt(np.mean(res ** 2)))))
        i = j + 1
    return out


# -- events ------------------------------------------------------------------------------------------------------------
EVENT_COLS = ["t", "type", "x", "y", "z", "speed", "vy", "seg", "how", "rms", "u", "v"]


def _is_flight(s: Segment, t, min_pts: int = 6, min_vy: float = 8.0) -> bool:
    """A ball sent along the court by a racket: enough points, moving along the court, starting at racket height
    (a toss fitted at the wrong depth looks like a slow ball 4-5 m up and is excluded)."""
    z0 = s.pos(t[s.i0])[0][2]
    return (s.i1 - s.i0 + 1) >= min_pts and abs(s.vel(t[s.i0])[0][1]) >= min_vy and -0.2 <= z0 <= 3.4


def _bounce_after(s: Segment, cam: Camera3D, cal, path: pd.DataFrame, nxt: Segment | None, window: float = 0.25):
    """Bounce at the end of flight s: the kink between the flight's image curve and what follows, mapped to the
    ground through the court homography. Returns (t, x, y, how) or None."""
    t, u, v = (path[c].to_numpy(float) for c in ("t", "u", "v"))
    te = t[s.i1]
    p_end, v_end = s.pos(te)[0], s.vel(te)[0]
    # time the fitted flight reaches the ground
    disc = v_end[2] ** 2 + 2 * G * p_end[2]
    if disc < 0:
        return None
    tz = te + (v_end[2] + np.sqrt(disc)) / G
    if tz - te > window or p_end[2] > 1.5:
        return None
    after = np.flatnonzero((t > te) & (t <= te + window))[:5]
    if nxt is not None and t[nxt.i0] - te <= 0.15 and nxt.vel(t[nxt.i0])[0][1] * v_end[1] > 0:
        def out_uv(tt):
            return cam.project(nxt.pos(tt))
        how = "kink"
    elif len(after) >= 2:
        A = np.c_[np.ones(len(after)), t[after] - te]
        cu, *_ = np.linalg.lstsq(A, u[after], rcond=None)
        cv, *_ = np.linalg.lstsq(A, v[after], rcond=None)

        def out_uv(tt):
            tt = np.atleast_1d(tt) - te
            return np.c_[cu[0] + cu[1] * tt, cv[0] + cv[1] * tt]
        how = "kink"
    else:
        uv = cam.project(s.pos(tz))
        xy = cal.to_court(uv)[0]
        if not (-3 <= xy[0] <= W + 3 and -5 <= xy[1] <= L + 5):
            return None
        return float(tz), float(xy[0]), float(xy[1]), "flight"
    grid = np.linspace(te - 0.02, min(tz + 0.08, te + window), 40)
    d = np.linalg.norm(cam.project(s.pos(grid)) - out_uv(grid), axis=1)
    tb = float(grid[int(np.argmin(d))])
    xy = cal.to_court(cam.project(s.pos(tb)))[0]
    return tb, float(xy[0]), float(xy[1]), how


def events(segs: list[Segment], path: pd.DataFrame, cam: Camera3D, cal, gap_s: float = 0.6) -> pd.DataFrame:
    """Hits: the start of a flight whose direction along the court is opposite to the previous flight, or that follows
    a pause (a serve). Bounces: the end of a flight that reaches the ground. Net: a flight that stops short of the net
    and is followed by a pause."""
    t = path["t"].to_numpy(float)
    fl = []
    for sg in segs:
        fast = (sg.i1 - sg.i0 + 1) >= 6 and abs(sg.vel(t[sg.i0])[0][1]) >= 8
        first_fast = fast and (not fl or t[sg.i0] - t[fl[-1].i1] > gap_s)
        if _is_flight(sg, t) or first_fast:             # the first fast flight after a pause is the serve, even if
            fl.append(sg)                               # its fitted height is off
    rows = []
    prev = None
    for k, s in enumerate(fl):
        t0 = t[s.i0]
        v0 = s.vel(t0)[0]
        new_rally = prev is None or t0 - t[prev.i1] > gap_s
        y0 = s.pos(t0)[0][1]
        away = (y0 - NET_Y) * v0[1] < 0                     # leaving the half it starts in, towards the net
        same = (not new_rally and prev.vel(t[prev.i1])[0][1] * v0[1] > 0
                and np.linalg.norm(prev.pos(t0)[0] - s.pos(t0)[0]) < 1.5)
        if (away or new_rally or prev.vel(t[prev.i1])[0][1] * v0[1] < 0) and not same:
            # the racket contact lies between the last path point that does not fit this flight and its first point
            before = np.flatnonzero((t < t0) & (t >= t0 - 0.3))
            ts = (t[before[-1]] + t0) / 2 if len(before) else t0 - 0.02
            p = s.pos(ts)[0]
            uv = cam.project(s.pos(ts))[0]
            rows.append((ts, "hit", p[0], p[1], p[2], float(np.linalg.norm(s.vel(ts)[0])), v0[1], k,
                         "after pause" if new_rally else ("reversal" if prev.vel(t[prev.i1])[0][1] * v0[1] < 0 else "leaves half"),
                         s.rms, uv[0], uv[1]))
        nxt_any = next((x for x in segs if t[x.i0] > t[s.i1]), None)
        b = _bounce_after(s, cam, cal, path, nxt_any)
        if b is not None:
            buv = cam.project(s.pos(b[0]))[0]
            rows.append((b[0], "bounce", b[1], b[2], 0.0, float(np.linalg.norm(s.vel(b[0])[0])), v0[1], k, b[3], s.rms,
                         buv[0], buv[1]))
        else:
            nxt = fl[k + 1] if k + 1 < len(fl) else None
            pe, ve = s.pos(t[s.i1])[0], s.vel(t[s.i1])[0]
            if (nxt is None or t[nxt.i0] - t[s.i1] > gap_s) and ve[1] != 0:
                tn = (NET_Y - pe[1]) / ve[1]
                if 0 <= tn <= 0.3:
                    pn = s.pos(t[s.i1] + tn)[0]
                    if pn[2] < 0.914 + 0.1:
                        nuv = cam.project([pn])[0]
                        rows.append((t[s.i1] + tn, "net", pn[0], NET_Y, pn[2], np.nan, v0[1], k, "flight", s.rms,
                                     nuv[0], nuv[1]))
        prev = s
    return pd.DataFrame(rows, columns=EVENT_COLS).sort_values("t").reset_index(drop=True)

