"""Synthetic singles match for demos and tests (no real footage needed).

A pinhole camera stands behind the near baseline, 7 m high. Two players serve and rally; the ball follows 3D physics
(gravity, a bounce that keeps 70 % of the horizontal and 75 % of the vertical speed, no air drag, so speeds are
average speeds). Serves can fault (net, long, wide); rally shots can go into the net, long or wide; a ball the
receiver cannot reach is a winner. Players run to the ball, recover towards the middle and sometimes come to the
net after a short ball. The server changes every 4 points and players do not change ends.

Every hit, bounce and point result is kept as ground truth, so the analysis can be scored against it. Frames are
drawn on demand. The detector stand-in misses the ball more often when it moves fast, adds false ball detections and
a ball lying still beside the court, and sees the umpire and a ball kid. Real footage is harder (motion blur, lighting,
crowds), so accuracy on this demo is an upper bound.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schema import CENTER_X, COURT_LENGTH as L, COURT_WIDTH as W, NET_Y, SERVICE_LINE_OFFSET, SINGLES_X0, SINGLES_X1
from tennis_match.court import NET_POINTS, CourtCal, fit, landmarks, line_segments

G = 9.81
NET_H = 0.914
BALL_R = 0.033
SHIRTS = {"A": (40, 40, 210), "B": (235, 235, 235)}        # BGR: red, white
PLAYER_H, PLAYER_W = 1.85, 0.7
STATIC = [(W + 1.8, NET_Y), (-1.6, NET_Y + 0.6)]          # umpire, ball kid
LOOSE_BALL = (W + 2.5, -3.0)                               # a ball lying still behind the court


REACH = 1.1                     # racket reach (m) from the player's centre
REACT, ACC, VMAX = 0.15, 8.0, 6.5


def _reach(t):
    """Distance a player standing still can cover in time t (reaction, then acceleration up to top speed)."""
    t = np.maximum(np.asarray(t, float) - REACT, 0.0)
    t1 = VMAX / ACC
    return np.where(t < t1, 0.5 * ACC * t ** 2, 0.5 * ACC * t1 ** 2 + VMAX * (t - t1))


def _stand(ball_xy, pos):
    d = np.asarray(ball_xy, float) - pos
    n = np.linalg.norm(d)
    return tuple(pos + d * max(n - REACH * 0.8, 0.0) / n) if n > 1e-6 else tuple(pos)


class Camera:
    """Pinhole camera behind the near baseline."""

    def __init__(self, w=1280, h=720, pos=(CENTER_X, -11.0, 7.0), look=(CENTER_X, 12.5, 0.0), f=1050.0):
        self.w, self.h = w, h
        self.C = np.array(pos, float)
        z = np.array(look, float) - self.C
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.R = np.vstack([x, y, z])
        self.f = f
        self.c = np.array([w / 2, h / 2])

    def project(self, P) -> np.ndarray:
        c = (np.asarray(P, float).reshape(-1, 3) - self.C) @ self.R.T
        return c[:, :2] / c[:, 2:3] * self.f + self.c

    def depth(self, P) -> np.ndarray:
        return ((np.asarray(P, float).reshape(-1, 3) - self.C) @ self.R.T)[:, 2]

    def ground_point(self, name: str) -> np.ndarray:
        return self.project([[*landmarks()[name], 0.0]])[0]

    def calibration(self, names=None) -> CourtCal:
        names = names or list(landmarks())
        return fit({n: tuple(self.ground_point(n)) for n in names})


def player_box(cam: Camera, x: float, y: float) -> np.ndarray:
    feet = cam.project([[x, y, 0.0]])[0]
    head = cam.project([[x, y, PLAYER_H]])[0]
    half = (feet[1] - head[1]) * PLAYER_W / PLAYER_H / 2
    return np.array([feet[0] - half, head[1], feet[0] + half, feet[1]])


@dataclass
class SyntheticTennis:
    cam: Camera
    fps: float
    players: pd.DataFrame          # f, t, pid, x, y
    ball: pd.DataFrame             # f, t, X, Y, Z, vis
    events: pd.DataFrame           # t, type (hit / bounce / net), pid, X, Y, Z, shot, point, inn, err, speed
    points: pd.DataFrame           # point, server, receiver, first_in, winner, end, err, hits, t0, t1
    names: dict = field(default_factory=lambda: {"A": "Player A", "B": "Player B"})
    marked: dict = field(default_factory=dict)

    def __post_init__(self):
        p = self.players.sort_values(["f", "pid"])
        self._P = p[["x", "y"]].to_numpy().reshape(-1, 2, 2)            # frame, (A, B), xy
        self._B = self.ball.sort_values("f")[["X", "Y", "Z", "vis"]].to_numpy(float)

    @property
    def n_frames(self) -> int:
        return len(self._B)

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps

    def frame(self, i: int) -> np.ndarray:
        return render(self, int(i))


class _Sim:
    def __init__(self, fps: float, sub: int, rng, near: str):
        self.fps, self.sub, self.dt, self.rng = fps, sub, 1.0 / (fps * sub), rng
        self.near, self.far = near, ("B" if near == "A" else "A")
        self.side = {self.near: -1, self.far: +1}
        self.pos = {p: np.array([CENTER_X, self._ready_y(p)]) for p in self.side}
        self.vel = {p: np.zeros(2) for p in self.side}
        self.at_net = {p: False for p in self.side}
        self.ball, self.bv, self.vis = np.array([CENTER_X, -2.0, 0.0]), np.zeros(3), False
        self.k, self.point = 0, 0
        self.P, self.B, self.E, self.points = [], [], [], []
        self.last_bounce = None

    # -- helpers ---------------------------------------------------------------------------------------------------
    @property
    def now(self) -> float:
        return self.k * self.dt

    def _ready_y(self, p) -> float:
        return NET_Y + self.side[p] * (NET_Y + 1.0)

    def _net_y(self, p) -> float:
        return NET_Y + self.side[p] * 2.8

    def _move(self, p, target, vmax, acc=8.0):
        d = np.asarray(target, float) - self.pos[p]
        n = np.linalg.norm(d)
        want = d / n * min(vmax, np.sqrt(2 * acc * n)) if n > 1e-6 else np.zeros(2)
        dv = want - self.vel[p]
        m, lim = np.linalg.norm(dv), acc * self.dt
        if m > lim:
            dv *= lim / m
        self.vel[p] = self.vel[p] + dv
        self.pos[p] = self.pos[p] + self.vel[p] * self.dt

    def tick(self, targets: dict):
        for p, (tg, vm) in targets.items():
            self._move(p, tg, vm)
        if self.k % self.sub == 0:
            a, b = self.pos["A"], self.pos["B"]
            self.P.append((self.k // self.sub, a[0], a[1], b[0], b[1]))
            self.B.append((self.k // self.sub, *self.ball, float(self.vis)))
        self.k += 1

    def ball_step(self):
        self.ball = self.ball + self.bv * self.dt
        self.bv[2] -= G * self.dt

    def _recover(self, p):
        if self.at_net[p]:
            return (CENTER_X + 0.5 * (self.pos[p][0] - CENTER_X), self._net_y(p)), 5.0
        return (CENTER_X + 0.3 * (self.pos[p][0] - CENTER_X), self._ready_y(p)), 5.0

    def _in(self, xy, hitter, shot, box=None) -> tuple[bool, str]:
        x, y = xy
        o = -self.side[hitter]                                        # side of the opponent
        if shot == "serve":
            x0, x1 = box
            depth_ok = (0 <= (y - NET_Y) * o <= SERVICE_LINE_OFFSET)
            if not depth_ok:
                return False, "long" if (y - NET_Y) * o > SERVICE_LINE_OFFSET else "net"
            return (x0 <= x <= x1), ("" if x0 <= x <= x1 else "wide")
        if (y - NET_Y) * o > NET_Y:
            return False, "long"
        if not SINGLES_X0 <= x <= SINGLES_X1:
            return False, "wide"
        return (y - NET_Y) * o >= 0, ""

    def predict(self, max_t=4.0):
        b, v = self.ball.copy(), self.bv.copy()
        out, t, dt, n = [], 0.0, 0.005, 0
        while t < max_t:
            b = b + v * dt; v[2] -= G * dt; t += dt
            if b[2] <= 0 and v[2] < 0:
                b[2] = 0.0; v[2] = -v[2] * 0.75; v[:2] *= 0.7; n += 1
            out.append((t, b[0], b[1], b[2], n))
        return np.array(out)

    def plan(self, r, hitter, shot, box=None):
        """(abs time, xy, kind, reachable) where the receiver meets the ball, or None to let it go (it lands out)."""
        tr = self.predict()
        s = self.side[r]
        b1 = tr[tr[:, 4] >= 1]
        first = b1[0] if len(b1) else None
        lands_in = first is not None and self._in(first[1:3], hitter, shot, box)[0]
        reached = (tr[:, 2] - self.pos[r][1]) * s >= 0
        if self.at_net[r] and shot != "serve":
            i = np.flatnonzero(reached & (tr[:, 4] == 0))
            if len(i) and 0.3 < tr[i[0], 3] < 2.4:
                t, x, y = tr[i[0], :3]
                ok = bool(self._can(r, np.array([t]), np.array([[x, y]]))[0])
                return self.now + t, np.array([x, y]), "volley", ok
        if not lands_in:
            return None
        after = tr[(tr[:, 4] == 1) & ((tr[:, 2] - NET_Y) * s > 0)]
        if not len(after):
            return None
        can = self._can(r, after[:, 0], after[:, 1:3])
        for lo, hi in ((0.4, 1.4), (0.4, 2.2)):
            ok = np.flatnonzero((after[:, 3] > lo) & (after[:, 3] < hi) & can)
            if len(ok):
                t, x, y = after[ok[0], :3]
                return self.now + t, np.array([x, y]), "ground", True
        j = int(np.argmax(after[:, 3]))
        return self.now + after[j, 0], after[j, 1:3].copy(), "ground", False

    def _can(self, r, t, xy):
        """Can player r get within racket reach of each point xy by time t? Moving the wrong way costs time."""
        d = xy - self.pos[r]
        n = np.linalg.norm(d, axis=1)
        u = d / np.maximum(n, 1e-6)[:, None]
        delay = np.maximum(-(u @ self.vel[r]), 0.0) / ACC
        return _reach(t - delay) * 0.9 + REACH >= n

    # -- strokes -----------------------------------------------------------------------------------------------------
    def hit(self, p, target, speed, shot, into_net=False):
        start = self.ball.copy()
        for _ in range(30):
            d = np.asarray(target, float) - start[:2]
            T = np.linalg.norm(d) / speed
            vz = (0.5 * G * T ** 2 - start[2]) / T
            tn = abs((NET_Y - start[1]) / (d[1] / T)) if d[1] else 0
            zn = start[2] + vz * tn - 0.5 * G * tn ** 2
            if into_net:
                vz2 = vz - (zn - NET_H * 0.5) / max(tn, 1e-3)
                vz = vz2
                break
            if zn >= NET_H + 0.25:
                break
            speed *= 0.93
        self.bv = np.array([d[0] / T, d[1] / T, vz])
        self.E.append({"t": self.now, "type": "hit", "pid": p, "X": start[0], "Y": start[1], "Z": start[2], "shot": shot,
                       "point": self.point, "inn": np.nan, "err": "", "speed": float(np.hypot(*self.bv[:2]))})

    def _dead(self, sec=1.5, vis_s=1.0):
        t0 = self.now
        while self.now - t0 < sec:
            self.ball_step()
            if self.ball[2] < 0:
                self.ball[2] = 0.0; self.bv[2] = -self.bv[2] * 0.6; self.bv[:2] *= 0.8
            self.bv[:2] *= 0.999
            if self.now - t0 > vis_s:
                self.vis = False
            self.tick({p: self._recover(p) for p in self.side})

    def fly(self, hitter, receiver, shot, box=None) -> str:
        pl = self.plan(receiver, hitter, shot, box)
        rec_target = _stand(pl[1], self.pos[receiver]) if pl else (self.pos[receiver][0], self._ready_y(receiver) if not self.at_net[receiver] else self._net_y(receiver))
        bounces, t0 = 0, self.now
        while True:
            prev = self.ball.copy()
            self.ball_step()
            if (prev[1] - NET_Y) * (self.ball[1] - NET_Y) < 0 and self.ball[2] < NET_H:
                self.E.append({"t": self.now, "type": "net", "pid": hitter, "X": self.ball[0], "Y": NET_Y, "Z": self.ball[2],
                               "shot": shot, "point": self.point, "inn": 0.0, "err": "net", "speed": np.nan})
                self.ball[1] = NET_Y - 0.15 * np.sign(self.bv[1])
                self.bv = np.array([0.0, -0.5 * np.sign(self.bv[1]), 0.0])
                self._dead()
                return "net"
            if self.ball[2] <= 0 and self.bv[2] < 0:
                self.ball[2] = 0.0
                bounces += 1
                inn, err = self._in(self.ball[:2], hitter, shot, box) if bounces == 1 else (np.nan, "")
                self.E.append({"t": self.now, "type": "bounce", "pid": hitter, "X": self.ball[0], "Y": self.ball[1], "Z": 0.0,
                               "shot": shot, "point": self.point, "inn": float(inn) if bounces == 1 else np.nan,
                               "err": err, "speed": np.nan})
                if bounces == 1:
                    self.last_bounce = self.ball[:2].copy()
                self.bv[2] = -self.bv[2] * 0.75
                self.bv[:2] *= 0.7
                if bounces == 1 and not inn:
                    self._dead()
                    return "out"
                if bounces == 2:
                    self._dead()
                    return "winner"
            self.tick({receiver: (rec_target, 6.5), hitter: self._recover(hitter)})
            if pl and self.now >= pl[0] and (pl[2] == "volley" or bounces >= 1):
                if pl[3] and np.linalg.norm(self.pos[receiver] - self.ball[:2]) < REACH + 0.3:
                    return "returned:" + pl[2]
                pl = None
                rec_target = tuple(self.pos[receiver])
            if self.now - t0 > 6:
                self._dead()
                return "winner"

    def toss(self, server):
        s = self.side[server]
        self.ball = np.array([self.pos[server][0] - 0.3 * s, self.pos[server][1] - 0.4 * s, 1.3])
        self.bv = np.array([0.0, 0.0, 5.9])
        self.vis = True
        while not (self.bv[2] < 0 and self.ball[2] <= 2.7):
            self.ball_step()
            self.tick({server: (tuple(self.pos[server]), 0.5)})

    def serve_spots(self, server, deuce):
        recv = self.far if server == self.near else self.near
        sgn = 1 if deuce else -1
        sp = np.array([CENTER_X + sgn * 1.0 * -self.side[server], self._ready_y(server) + 0.7 * self.side[server]])
        rp = np.array([CENTER_X + sgn * 2.8 * -self.side[recv], self._ready_y(recv)])
        x_edge = CENTER_X + sgn * -self.side[recv] * (SINGLES_X1 - CENTER_X)
        box = tuple(sorted((CENTER_X, x_edge)))
        return sp, rp, box

    # -- a point -----------------------------------------------------------------------------------------------------
    def play_point(self, server):
        rng = self.rng
        self.point += 1
        recv = self.far if server == self.near else self.near
        deuce = (self.point - 1) % 2 == 0
        sp, rp, box = self.serve_spots(server, deuce)
        self.pos[server], self.pos[recv] = sp.copy(), rp.copy()
        self.vel = {p: np.zeros(2) for p in self.side}
        self.at_net = {p: False for p in self.side}
        rec = {"point": self.point, "server": server, "receiver": recv, "first_in": True, "t0": self.now, "err": ""}
        hits, winner, end = 0, None, None
        o = self.side[recv]
        for attempt in (1, 2):
            self.toss(server)
            good = rng.random() < (0.62 if attempt == 1 else 0.88)
            aim = rng.choice(["wide", "body", "T"], p=[0.35, 0.25, 0.4])
            outer = box[1] if abs(box[1] - CENTER_X) > abs(box[0] - CENTER_X) else box[0]
            tx = {"wide": outer - 0.4 * np.sign(outer - CENTER_X), "T": CENTER_X + 0.3 * np.sign(outer - CENTER_X),
                  "body": (box[0] + box[1]) / 2}[aim] + rng.normal(0, 0.25)
            ty = NET_Y + o * (SERVICE_LINE_OFFSET - 0.8 + rng.normal(0, 0.4))
            tx = float(np.clip(tx, box[0] + 0.1, box[1] - 0.1))
            ty = float(NET_Y + o * np.clip((ty - NET_Y) * o, 1.0, SERVICE_LINE_OFFSET - 0.1))
            into_net = False
            if not good:
                kind = rng.choice(["net", "long", "wide"], p=[0.4, 0.35, 0.25])
                if kind == "long":
                    ty = NET_Y + o * (SERVICE_LINE_OFFSET + rng.uniform(0.3, 1.5))
                elif kind == "wide":
                    tx = outer + np.sign(outer - CENTER_X) * rng.uniform(0.2, 1.0)
                else:
                    into_net = True
            speed = rng.uniform(33, 42) if attempt == 1 else rng.uniform(24, 29)
            self.hit(server, (tx, ty), speed, "serve", into_net)
            hits = 1
            out = self.fly(server, recv, "serve", box)
            if out in ("net", "out"):
                if attempt == 1:
                    rec["first_in"] = False
                    self.vis = False
                    t0 = self.now
                    while self.now - t0 < 3.0:
                        self.tick({server: (tuple(sp), 2.0), recv: (tuple(rp), 2.0)})
                    self.pos[server] = sp.copy()
                    continue
                winner, end, rec["err"] = recv, "double fault", self.E[-1]["err"] or "net"
                break
            if out == "winner":
                winner, end = server, "ace"
                break
            hitter, other, kind_in = recv, server, out.split(":")[1]
            while True:
                hits += 1
                short = self.last_bounce is not None and abs(self.last_bounce[1] - NET_Y) < 6.0
                oo = self.side[other]
                volley = kind_in == "volley"
                fast = np.linalg.norm(self.vel[hitter]) > 4.0
                err = rng.random() < 0.11 + 0.08 * fast + 0.06 * volley
                tx = rng.choice([SINGLES_X0 + 1.5, CENTER_X, SINGLES_X1 - 1.5], p=[0.36, 0.28, 0.36]) + rng.normal(0, 0.6)
                tx = float(np.clip(tx, SINGLES_X0 + 0.3, SINGLES_X1 - 0.3))
                depth = rng.uniform(3.0, 7.5) if volley else rng.uniform(1.0, 6.0)
                ty = NET_Y + oo * ((depth if volley else NET_Y - depth))
                into_net, ek = False, ""
                if err:
                    ek = rng.choice(["net", "long", "wide"], p=[0.4, 0.33, 0.27])
                    if ek == "long":
                        ty = NET_Y + oo * (NET_Y + rng.uniform(0.3, 2.0))
                    elif ek == "wide":
                        tx = (SINGLES_X1 + rng.uniform(0.2, 1.2)) if rng.random() < 0.5 else (SINGLES_X0 - rng.uniform(0.2, 1.2))
                    else:
                        into_net = True
                speed = rng.uniform(13, 19) if volley else rng.uniform(19, 28)
                self.hit(hitter, (tx, ty), speed, "volley" if volley else "groundstroke", into_net)
                if not volley and short and rng.random() < 0.5:
                    self.at_net[hitter] = True
                out = self.fly(hitter, other, "volley" if volley else "groundstroke")
                if out.startswith("returned"):
                    hitter, other, kind_in = other, hitter, out.split(":")[1]
                    continue
                if out in ("net", "out"):
                    winner, end, rec["err"] = other, "error", self.E[-1]["err"] or out
                else:
                    winner, end = hitter, "winner"
                break
            break
        rec.update(winner=winner, end=end, hits=hits, t1=self.now)
        self.points.append(rec)

    def walk(self, server, sec):
        deuce = self.point % 2 == 0
        sp, rp, _ = self.serve_spots(server, deuce)
        recv = self.far if server == self.near else self.near
        self.vis = False
        t0 = self.now
        while self.now - t0 < sec:
            self.tick({server: (tuple(sp), 2.2), recv: (tuple(rp), 2.2)})


def simulate(seconds: float = 120.0, fps: float = 25.0, seed: int = 5, near: str = "A", sub: int = 4) -> SyntheticTennis:
    """Play points until `seconds` of video are filled."""
    rng = np.random.default_rng(seed)
    sim = _Sim(fps, sub, rng, near)
    server = near
    sim.walk(server, 2.0)
    while sim.now < seconds:
        sim.play_point(server)
        if sim.point % 4 == 0:
            server = sim.far if server == sim.near else sim.near
        sim.walk(server, rng.uniform(6, 9))
    P = np.array(sim.P)
    f = P[:, 0].astype(int)
    players = pd.concat([pd.DataFrame({"f": f, "pid": "A", "x": P[:, 1], "y": P[:, 2]}),
                         pd.DataFrame({"f": f, "pid": "B", "x": P[:, 3], "y": P[:, 4]})], ignore_index=True)
    players["t"] = players["f"] / fps
    B = np.array(sim.B)
    ball = pd.DataFrame({"f": B[:, 0].astype(int), "X": B[:, 1], "Y": B[:, 2], "Z": B[:, 3], "vis": B[:, 4] > 0.5})
    ball["t"] = ball["f"] / fps
    cam = Camera()
    m = SyntheticTennis(cam, fps, players, ball, pd.DataFrame(sim.E), pd.DataFrame(sim.points))
    names = ["Singles corner: near-left", "Singles corner: near-right", "Singles corner: far-right", "Singles corner: far-left",
             "Near T (service line x centre line)", "Far T (service line x centre line)"]
    m.marked = {n: tuple(np.round(cam.ground_point(n) + rng.normal(0, 1.0, 2), 1)) for n in names}
    for n in ("Net top at the centre strap (0.914 m)", "Net post top: left (1.07 m)", "Net post top: right (1.07 m)"):
        m.marked[n] = tuple(np.round(cam.project([NET_POINTS[n]])[0] + rng.normal(0, 1.0, 2), 1))
    return m


def render(m: SyntheticTennis, i: int) -> np.ndarray:
    import cv2
    cam = m.cam
    img = np.full((cam.h, cam.w, 3), (70, 120, 70), np.uint8)
    area = cam.project([[-4, -7, 0], [W + 4, -7, 0], [W + 4, L + 7, 0], [-4, L + 7, 0]]).astype(np.int32)
    cv2.fillPoly(img, [area], (150, 105, 60))
    inner = cam.project([[0, 0, 0], [W, 0, 0], [W, L, 0], [0, L, 0]]).astype(np.int32)
    cv2.fillPoly(img, [inner], (160, 115, 55))
    for a, b in line_segments():
        uv = cam.project([[*a, 0], [*b, 0]]).astype(int)
        cv2.line(img, tuple(uv[0]), tuple(uv[1]), (240, 240, 240), 2, cv2.LINE_AA)
    i = int(np.clip(i, 0, m.n_frames - 1))
    pl = m._P[i]
    ball = m._B[i]
    # far objects first
    objs = [("p", "A", *pl[0]), ("p", "B", *pl[1])] + [("s", "", x, y) for x, y in STATIC]
    objs.sort(key=lambda o: -o[3])
    drawn_net = False
    for kind, pid, x, y in objs:
        if not drawn_net and y < NET_Y:
            img = _draw_net(img, cam)
            drawn_net = True
        x1, y1, x2, y2 = player_box(cam, x, y)
        h = y2 - y1
        shirt = SHIRTS[pid] if kind == "p" else (60, 60, 60)
        cv2.rectangle(img, (int(x1 + 0.25 * (x2 - x1)), int(y1)), (int(x2 - 0.25 * (x2 - x1)), int(y1 + 0.14 * h)), (70, 150, 220), -1)
        cv2.rectangle(img, (int(x1), int(y1 + 0.14 * h)), (int(x2), int(y1 + 0.55 * h)), shirt, -1)
        cv2.rectangle(img, (int(x1 + 0.12 * (x2 - x1)), int(y1 + 0.55 * h)), (int(x2 - 0.12 * (x2 - x1)), int(y2)), (35, 35, 35), -1)
    if not drawn_net:
        img = _draw_net(img, cam)
    lb = cam.project([[*LOOSE_BALL, BALL_R]])[0]
    cv2.circle(img, (int(lb[0]), int(lb[1])), 3, (60, 235, 225), -1, cv2.LINE_AA)
    if ball[3] > 0.5:
        u, v = cam.project([ball[:3]])[0]
        r = max(2, int(round(cam.f * BALL_R / cam.depth([ball[:3]])[0])))
        cv2.circle(img, (int(u), int(v)), r, (60, 240, 230), -1, cv2.LINE_AA)
    return img


def _draw_net(img, cam):
    import cv2
    net = cam.project([[-0.9, NET_Y, 0], [W + 0.9, NET_Y, 0], [W + 0.9, NET_Y, NET_H], [-0.9, NET_Y, NET_H]]).astype(np.int32)
    over = img.copy()
    cv2.fillPoly(over, [net], (40, 40, 40))
    img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    cv2.line(img, tuple(net[3]), tuple(net[2]), (245, 245, 245), 2, cv2.LINE_AA)
    return img


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls, self.id = xyxy, conf, cls, None


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class SyntheticDetector:
    """Detector stand-in. The analysis calls set_index(i) before predict() so frames can be skipped."""

    def __init__(self, m: SyntheticTennis, ball_miss: float = 0.15, fast_miss: float = 0.4, false_rate: float = 0.03,
                 loose_ball: float = 0.5, jitter_px: float = 1.0, seed: int = 2):
        self.m, self.i = m, 0
        self.ball_miss, self.fast_miss, self.false_rate, self.loose, self.jitter = ball_miss, fast_miss, false_rate, loose_ball, jitter_px
        self.rng = np.random.default_rng(seed)
        B = m._B
        uv = m.cam.project(B[:, :3])
        self._uv = uv
        self._px_speed = np.r_[0.0, np.hypot(*np.diff(uv, axis=0).T)]

    def set_index(self, i: int):
        self.i = int(i)

    def predict(self, frame=None, conf=0.2, classes=None, imgsz=None, verbose=False):
        m, i, rng = self.m, min(self.i, self.m.n_frames - 1), self.rng
        self.i += 1
        xy, cf, cls = [], [], []
        for x, y in list(m._P[i]) + STATIC:
            xy.append(player_box(m.cam, x, y) + rng.normal(0, 1.5, 4)); cf.append(rng.uniform(0.55, 0.95)); cls.append(0)
        X, Y, Z, vis = m._B[i]
        if vis > 0.5 and rng.random() > (self.fast_miss if self._px_speed[i] > 25 else self.ball_miss):
            u, v = self._uv[i] + rng.normal(0, self.jitter, 2)
            r = max(2.0, m.cam.f * BALL_R / m.cam.depth([[X, Y, Z]])[0])
            xy.append([u - r, v - r, u + r, v + r]); cf.append(rng.uniform(0.2, 0.6)); cls.append(32)
        if rng.random() < self.loose:
            u, v = m.cam.project([[*LOOSE_BALL, BALL_R]])[0]
            xy.append([u - 3, v - 3, u + 3, v + 3]); cf.append(0.3); cls.append(32)
        if rng.random() < self.false_rate:
            u, v = rng.uniform(0, m.cam.w), rng.uniform(m.cam.h * 0.25, m.cam.h)
            xy.append([u - 2, v - 2, u + 2, v + 2]); cf.append(0.22); cls.append(32)
        return [_Result(_Boxes(np.array(xy, float).reshape(-1, 4), np.array(cf, float), np.array(cls, int)))]
