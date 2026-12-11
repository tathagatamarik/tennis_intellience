"""Point-by-point tennis match simulator with coupled shot placement and court movement.

Each shot is generated in the hitter's own frame (hitter's baseline at y = 0). The receiver's movement to the
ball is constrained by their maximum speed, a reaction delay and racket reach; the resulting "stretch" drives
winners (ball not reachable) and forced errors. Unforced-error rates depend on stroke, fatigue, pressure and
rally length. Scoring follows the standard rules (deuce / advantage, tiebreak at 6-6, best of 3 sets).

Stored coordinates are normalised so the squad player is always at the y = 0 end (see core/schema.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.schema import CENTER_X, COURT_LENGTH as L, COURT_WIDTH as W, NET_Y, SINGLES_X0, SINGLES_X1
from simulation.players import Profile
from utils.movement import high_intensity_moves, kinematics

FORMATS = {"best_of_3": dict(games=6, best_of=3), "short_sets": dict(games=4, best_of=3)}
REACH = 0.9            # racket reach (m)
REACTION_S = 0.18      # split-step / reaction delay (s)
FEASIBLE = 1.12        # sustainable mean speed = vmax / FEASIBLE
KERNEL = np.r_[np.arange(1, 7), np.arange(5, 0, -1)].astype(float) / 36.0   # 1.1 s triangular smoother
GAME_PTS = ("0", "15", "30", "40")


def flip(x, y):
    return W - np.asarray(x, dtype=float), L - np.asarray(y, dtype=float)


def _sig(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


@dataclass
class Side:
    prof: Profile
    mods: dict
    who: str                                   # "player" | "opponent"
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))   # local frame
    keys: list = field(default_factory=list)   # (t, x_local, y_local)
    fatigue: float = 0.0
    load: float = 0.0
    at_net: bool = False

    @property
    def hs(self) -> float:                     # +1 right-handed (forehand on +x side of local frame)
        return 1.0 if self.prof.hand == "R" else -1.0

    def vmax(self) -> float:
        return self.prof.move * self.mods["move_speed"] * (1 - 0.12 * self.fatigue)

    def key(self, t: float, p) -> None:
        p = np.asarray(p, dtype=float)
        if self.keys and t <= self.keys[-1][0] + 0.05:
            t = self.keys[-1][0] + 0.05
        self.keys.append((float(t), float(p[0]), float(p[1])))
        self.pos = p.copy()


@dataclass
class MatchResult:
    points: list
    shots: list
    tracks: list            # dicts with point_id, who, t, x, y (stored frame), only when track=True
    squad_shots: list       # internal: (shot_id, t, stroke, speed_kmh, fatigue, set_no, serve_no)
    summary: dict


class MatchSim:
    def __init__(self, player: Profile, opp: Profile, pmods: dict, omods: dict, rng: np.random.Generator,
                 session_id: str, fmt: str = "best_of_3", track: bool = False, hz: int = 10,
                 thresholds: dict | None = None):
        self.S = {"player": Side(player, pmods, "player"), "opponent": Side(opp, omods, "opponent")}
        self.r = rng
        self.sid = session_id
        self.fmt = FORMATS[fmt]
        self.track = track
        self.hz = hz
        self.T = thresholds
        self.points, self.shots, self.tracks, self.squad_shots = [], [], [], []
        self.mv = dict(distance=0.0, hi=0, vmax=0.0, court_s=0.0)
        self.n_long = 0

    # ------------------------------------------------------------------ shot mechanics
    def _stroke(self, H: Side, contact, came_from, incoming_lob: bool) -> str:
        if H.at_net:
            return "smash" if incoming_lob else "volley"
        dx = (contact[0] - came_from[0]) * H.hs + H.prof.fh_runaround * 0.8
        return "forehand" if self.r.random() < _sig(1.8 * dx) else "backhand"

    def _spin(self, H: Side, stroke: str, stretch: float) -> str:
        if stroke in ("volley", "smash"):
            return "flat" if stroke == "smash" else "slice"
        if stroke == "forehand":
            w = np.array([0.85, 0.12, 0.03])
        elif H.prof.backhand == "one-handed":
            w = np.array([0.55, 0.05, 0.40])
        else:
            w = np.array([0.80, 0.10, 0.10])
        if stretch > 0.8:
            w = w + np.array([0.0, 0.0, 0.35])
        w = w / w.sum()
        return ("topspin", "flat", "slice")[int(self.r.choice(3, p=w))]

    def _speed(self, H: Side, stroke: str, spin: str, stretch: float, is_return: bool) -> float:
        base = {"forehand": 120.0, "backhand": 111.0, "volley": 88.0, "smash": 148.0}[stroke]
        if spin == "slice":
            base = 86.0
        elif spin == "flat":
            base *= 1.08
        if is_return:
            base *= 0.9
        v = base * (0.9 + 0.1 * H.prof.aggression) * (1 - 0.07 * H.fatigue)
        v *= 1 - 0.25 * max(0.0, stretch - 0.6)
        return float(max(45.0, v * self.r.normal(1.0, 0.07)))

    def _target(self, H: Side, hit, stroke: str, stretch: float):
        r = self.r
        s = np.sign(hit[0] - CENTER_X) or (1.0 if stroke == "forehand" else -1.0) * H.hs
        cross = H.prof.cross_share * (1.15 if stretch > 0.9 else 1.0)
        w = np.array([cross, 0.26, max(0.05, 1 - cross - 0.26)])
        d = ("cross", "middle", "line")[int(r.choice(3, p=w / w.sum()))]
        if stroke in ("volley", "smash"):
            d = "line" if r.random() < 0.45 else "cross"
        if d == "cross":
            lx = CENTER_X - s * r.uniform(1.6, 3.7)
        elif d == "line":
            lx = CENTER_X + s * r.uniform(1.6, 3.7)
        else:
            lx = CENTER_X + r.normal(0, 0.9)
        wd = np.array([0.42, 0.43, 0.15]) + np.array([-0.12, 0.0, 0.12]) * (stretch > 0.9)
        if stroke == "volley":
            wd = np.array([0.15, 0.45, 0.40])
        dep = ("deep", "mid", "short")[int(r.choice(3, p=wd / wd.sum()))]
        ly = {"deep": r.uniform(20.4, 23.3), "mid": r.uniform(16.8, 20.4), "short": r.uniform(12.9, 16.8)}[dep]
        return d, dep, float(lx), float(ly)

    def _reach(self, Rr: Side, hit_h, land_h, v_kmh: float, t_hit: float, spin: str, lob: bool = False):
        """Receiver's contact time, ball contact point and body position (receiver frame) and stretch."""
        hx, hy = flip(*hit_h)
        lx, ly = flip(*land_h)
        hit, land = np.array([hx, hy]), np.array([lx, ly])
        v = max(v_kmh, 40.0) / 3.6
        seg = land - hit
        dist = float(np.hypot(*seg))
        u = seg / max(dist, 1e-6)
        if Rr.at_net and not lob:
            frac = np.clip((hit[1] - Rr.pos[1]) / max(hit[1] - land[1], 1e-6), 0.2, 1.0) if hit[1] != land[1] else 1.0
            contact = hit + seg * frac
            t_c = t_hit + dist * frac / (0.80 * v)
        else:
            c = (2.4 if spin == "slice" else 3.2) + 0.012 * v_kmh
            if lob:
                c = 1.5
            contact = land + u * c
            contact[0] = np.clip(contact[0], -2.5, W + 2.5)
            contact[1] = max(contact[1], -5.0)
            t_c = t_hit + dist / (0.78 * v) + c / (0.5 * v) + (0.9 if lob else 0.0)
        if lob and Rr.at_net:
            Rr.at_net = False
        start = Rr.pos.copy()
        avail = max(t_c - t_hit - REACTION_S, 0.1)
        cap = avail * Rr.vmax() / FEASIBLE
        d = float(np.hypot(*(contact - start)))
        stretch = max(0.0, d - REACH) / cap
        if d - REACH <= cap:
            body = contact - (contact - start) / max(d, 1e-6) * min(REACH * 0.5, d)
        else:
            body = start + (contact - start) * cap / d
        return t_c, contact, body, stretch

    def _recover(self, H: Side, t_from: float, t_to: float, body):
        target = np.array([CENTER_X + 0.3 * (body[0] - CENTER_X), 7.6 if H.at_net else -0.9])
        d = float(np.hypot(*(target - body)))
        cap = max(t_to - t_from, 0.05) * H.vmax() / (FEASIBLE * 1.25)
        p = target if d <= cap else body + (target - body) * cap / d
        H.key(t_to, p)

    def _ue_prob(self, H: Side, stroke: str, shot_no: int, pressure: bool, v_kmh: float) -> float:
        p = {"forehand": H.prof.ue_fh, "backhand": H.prof.ue_bh, "volley": 0.05, "smash": 0.06}[stroke]
        p *= 1 + 1.4 * H.fatigue
        if pressure:
            p *= 1 + 0.4 * (1 - H.prof.composure)
        p *= 1 + 0.5 * (H.prof.aggression - 1)
        p *= 1 + 0.015 * max(0, shot_no - 6)
        if stroke == "backhand" and shot_no >= 5:
            p *= H.mods["bh_long_ue"]
        p *= 1 + 0.6 * max(0.0, (v_kmh - 125) / 40)
        return float(min(p, 0.6))

    # ------------------------------------------------------------------ one point
    def play_point(self, server: str, side: str, pressure: bool, t0: float, ids: dict) -> dict:
        r = self.r
        S, R = self.S[server], self.S["opponent" if server == "player" else "player"]
        for X in (S, R):
            X.keys, X.at_net = [], False
        sx = CENTER_X + (0.9 if side == "deuce" else -0.9)
        S.key(t0, (sx, -0.25))
        rx = CENTER_X + (2.1 if side == "deuce" else -2.1)
        R.key(t0, (rx, -1.2))
        shot_no, rally, t, faults = 0, 0, t0 + 1.0, 0
        pid = ids["point_id"]
        land = None
        serve_no, speed, target, first_in = 0, np.nan, "", False
        for serve_no in (1, 2):
            if serve_no == 2:
                t += 5.0
                R.key(t - 1.0, (rx, -0.3))
            pin = (S.prof.first_in if serve_no == 1 else S.prof.second_in)
            pin = pin - 0.14 * S.fatigue - (0.03 * (1 - S.prof.composure) if pressure else 0.0)
            mix = S.prof.serve_mix[side]
            w = np.array([mix["wide"], mix["body"], mix["T"]])
            if serve_no == 2:
                w = 0.5 * w + 0.5 * np.array([0.25, 0.5, 0.25])
            target = ("wide", "body", "T")[int(r.choice(3, p=w / w.sum()))]
            sm = S.mods
            speed = S.prof.serve_kmh * sm["serve_speed"] * (1 - 0.09 * S.fatigue) * r.normal(1.0, 0.03 * sm["serve_cv"])
            speed *= 1.0 if serve_no == 1 else 0.80
            speed = float(np.clip(speed, 90, 240))
            if side == "deuce":
                lx = {"wide": r.uniform(1.6, 2.4), "body": r.uniform(2.9, 3.9), "T": r.uniform(4.6, 5.35)}[target]
            else:
                lx = {"T": r.uniform(5.62, 6.4), "body": r.uniform(7.1, 8.1), "wide": r.uniform(8.6, 9.4)}[target]
            ly = r.uniform(16.4, 18.1)
            shot_no += 1
            sid = f"{pid}-S{shot_no:02d}"
            hit = (sx, 0.3)
            if r.random() >= pin:
                kind = r.choice(3)
                if kind == 0:
                    ly = NET_Y - 0.05
                elif kind == 1:
                    ly = r.uniform(18.4, 19.6)
                else:
                    lx = lx + (-1.0 if lx < CENTER_X else 1.0) * r.uniform(0.4, 1.2)
                self._shot(sid, pid, S, shot_no, t, "serve", False, "flat", speed, 0.0, hit, (lx, ly), target, "", "fault",
                           serve_no)
                faults += 1
                continue
            first_in = serve_no == 1
            land = (lx, ly)
            break
        if land is None:   # double fault
            S.key(t + 1.0, (sx, 0.0))
            R.key(t + 1.0, (rx, -0.3))
            return self._end(ids, server, side, R.who, "double_fault", S.who, "serve", 0, t0, t + 1.0, serve_no, False,
                             speed, target)
        spin_rpm = r.normal(2600 if serve_no == 2 else 1500, 300)
        rally = 1
        # ace / unreturned
        sf = (speed / max(S.prof.serve_kmh, 1)) ** 4
        tf = {"wide": 1.2, "T": 1.25, "body": 0.35}[target]
        p_ace = S.prof.ace * sf * tf * (1.0 if serve_no == 1 else 0.12)
        p_unret = (0.15 if serve_no == 1 else 0.05) * sf * (1 + (S.prof.rating - R.prof.rating) / 600)
        res = "in"
        u = r.random()
        if u < p_ace:
            res = "winner"
        self._shot(f"{pid}-S{shot_no:02d}", pid, S, shot_no, t, "serve", False, "flat" if serve_no == 1 else "topspin",
                   speed, spin_rpm, (sx, 0.3), land, target, "", res, serve_no)
        if res == "winner":
            S.key(t + 1.2, (sx, 0.5))
            R.key(t + 1.2, R.pos + np.array([0.0, 0.0]))
            return self._end(ids, server, side, S.who, "ace", S.who, "serve", 1, t0, t + 1.2, serve_no, first_in, speed, target)
        if S.prof.net > 0 and serve_no == 1 and r.random() < S.prof.net * 0.8:
            S.at_net = True
        t_c, contact, body, stretch = self._reach(R, (sx, 0.3), land, speed, t, "flat")
        R.key(t + REACTION_S, R.pos)
        R.key(t_c, body)
        self._recover(S, t, t_c, np.array([sx, 0.6]))
        if u < p_ace + p_unret or stretch > 1.6:
            R.key(t_c + 0.8, body)
            S.key(t_c + 0.8, S.pos)
            return self._end(ids, server, side, S.who, "serve_unreturned", S.who, "serve", 1, t0, t_c + 0.8, serve_no,
                             first_in, speed, target)
        # ------------------------------------------------------------ rally
        H, O = R, S
        came_from = np.array([rx, -1.2])
        incoming_v, incoming_lob, inc_depth = speed, False, "deep"
        q_in = 0.5 * np.clip((speed - 100) / 80, 0, 1) + 0.25
        while True:
            shot_no += 1
            rally += 1
            stroke = self._stroke(H, contact, came_from, incoming_lob)
            spin = self._spin(H, stroke, stretch)
            is_ret = rally == 2
            v = self._speed(H, stroke, spin, stretch, is_ret)
            p_fe = 0.01 + 0.26 * float(np.clip(stretch - 0.8, 0, 1.2)) + 0.05 * q_in
            p_ue = self._ue_prob(H, stroke, rally, pressure, v)
            d, dep, lx, ly = self._target(H, contact, stroke, stretch)
            lob = False
            if O.at_net and stroke in ("forehand", "backhand") and r.random() < 0.14:
                lob, v, dep, ly, spin = True, r.uniform(55, 75), "deep", r.uniform(20.5, 23.0), "topspin"
            spin_rpm = {"topspin": r.normal(2300 if stroke == "forehand" else 1900, 400), "flat": r.normal(800, 200),
                        "slice": r.normal(1300, 300)}[spin]
            u = r.random()
            sid = f"{pid}-S{shot_no:02d}"
            if u < p_fe + p_ue:
                et = "forced_error" if u < p_fe else "unforced_error"
                if r.random() < 0.5:
                    ly = NET_Y - 0.05
                    res = "error_net"
                else:
                    res = "error_out"
                    if r.random() < 0.5:
                        ly = r.uniform(L + 0.2, L + 1.6)
                    else:
                        lx = (SINGLES_X0 - r.uniform(0.2, 1.2)) if lx < CENTER_X else (SINGLES_X1 + r.uniform(0.2, 1.2))
                self._shot(sid, pid, H, shot_no, t_c, stroke, is_ret, spin, v, spin_rpm, contact, (lx, ly), d, dep, res, 0)
                H.key(t_c + 0.9, body)
                O.key(t_c + 0.9, O.pos)
                return self._end(ids, server, side, O.who, et, H.who, stroke, rally, t0, t_c + 0.9, serve_no, first_in,
                                 speed, target)
            # shot in: does the opponent reach it?
            if H.prof.net > 0 and not H.at_net and contact[1] > 1.5 and stroke in ("forehand", "backhand") \
                    and r.random() < H.prof.net * 2.5:
                H.at_net = True
            t_n, c_n, b_n, st_n = self._reach(O, contact, (lx, ly), v, t_c, spin, lob)
            p_win = _sig((st_n - 1.3) * 6.0)
            if stroke in ("volley", "smash"):
                p_win = min(1.0, p_win * 1.6 + 0.08)
            win = r.random() < p_win
            self._shot(sid, pid, H, shot_no, t_c, stroke, is_ret, spin, v, spin_rpm, contact, (lx, ly), d, dep,
                       "winner" if win else "in", 0)
            O.key(t_c + REACTION_S, O.pos)
            O.key(t_n, b_n)
            self._recover(H, t_c, t_n, body)
            if win:
                O.key(t_n + 0.6, b_n)
                H.key(t_n + 0.6, H.pos)
                return self._end(ids, server, side, H.who, "winner", H.who, stroke, rally, t0, t_n + 0.6, serve_no,
                                 first_in, speed, target)
            q_in = 0.5 * np.clip((v - 95) / 60, 0, 1) + (0.3 if dep == "deep" else 0.0) + 0.2 * abs(lx - CENTER_X) / 4
            came_from = O.keys[-2][1:] if len(O.keys) >= 2 else O.pos
            came_from = np.asarray(came_from)
            H, O = O, H
            t_c, contact, body, stretch, incoming_lob = t_n, c_n, b_n, st_n, lob

    # ------------------------------------------------------------------ records
    def _shot(self, sid, pid, H: Side, shot_no, t, stroke, is_ret, spin, v, rpm, hit, land, direction, depth, res, serve_no):
        hx, hy, lx, ly = float(hit[0]), float(hit[1]), float(land[0]), float(land[1])
        if H.who == "opponent":
            hx, hy = flip(hx, hy)
            lx, ly = flip(lx, ly)
        self.shots.append({
            "shot_id": sid, "point_id": pid, "session_id": self.sid, "player_id": self.S["player"].prof.pid,
            "hitter": H.who, "shot_no": shot_no, "t": round(float(t), 2), "stroke": stroke, "is_return": bool(is_ret),
            "spin": spin, "speed_kmh": round(float(v), 1), "spin_rpm": round(float(max(rpm, 0.0)), 0),
            "hit_x": round(float(hx), 2), "hit_y": round(float(hy), 2), "land_x": round(float(lx), 2),
            "land_y": round(float(ly), 2), "direction": direction, "depth": depth, "result": res,
            "provenance": "simulated"})
        if H.who == "player":
            self.squad_shots.append((sid, float(t), stroke, float(v), float(H.fatigue), serve_no))

    def _end(self, ids, server, side, winner, end_type, end_by, end_stroke, rally, t0, t_end, serve_no, first_in,
             speed, target) -> dict:
        row = {
            "point_id": ids["point_id"], "session_id": self.sid, "player_id": self.S["player"].prof.pid,
            "set_no": ids["set_no"], "game_no": ids["game_no"], "point_in_game": ids["point_in_game"],
            "is_tiebreak": ids["is_tiebreak"], "server": server, "serve_side": side, "serve_no": int(serve_no),
            "first_serve_in": bool(first_in), "serve_speed_kmh": round(float(speed), 1), "serve_target": target,
            "rally_length": int(rally), "winner": winner, "end_type": end_type, "end_by": end_by,
            "end_stroke": end_stroke, "break_point": ids["break_point"], "pressure": ids["pressure"],
            "game_score": ids["game_score"], "set_score": ids["set_score"], "t_start": round(float(t0), 2),
            "t_end": round(float(t_end), 2), "provenance": "simulated"}
        self._movement(ids["point_id"], t0, t_end)
        return row

    def _movement(self, point_id: str, t0: float, t_end: float) -> None:
        n = max(int(np.floor((t_end - t0) * self.hz)) + 1, 2)
        tt = t0 + np.arange(n) / self.hz
        mv = self.T["movement"] if self.T else None
        for who, X in self.S.items():
            k = np.array(X.keys)
            x = np.interp(tt, k[:, 0], k[:, 1])
            y = np.interp(tt, k[:, 0], k[:, 2])
            pad = len(KERNEL) // 2
            for _ in range(2):   # two passes: bounded, realistic accelerations
                x = np.convolve(np.pad(x, pad, mode="edge"), KERNEL, mode="valid")
                y = np.convolve(np.pad(y, pad, mode="edge"), KERNEL, mode="valid")
            if who == "opponent":
                x, y = flip(x, y)
            sp, ac, st = kinematics(x, y, self.hz)
            if who == "player":
                self.mv["distance"] += float(st.sum())
                self.mv["vmax"] = max(self.mv["vmax"], float(sp.max()))
                self.mv["court_s"] += float(tt[-1] - tt[0])
                if mv:
                    self.mv["hi"] += high_intensity_moves(sp, ac, self.hz, mv["hi_speed_ms"], mv["hi_accel_ms2"],
                                                          mv["min_duration_s"], mv["merge_gap_s"])
            # within-point load drives fatigue (player and opponent alike)
            X.load += float(tt[-1] - tt[0]) + 0.25 * float(st.sum())
            k_eff = (1.25 - X.prof.endurance) * X.mods["fatigue_k"]
            X.fatigue = float(np.clip(X.load * k_eff / 4200.0, 0, 1))
            if self.track:
                self.tracks.append({"point_id": point_id, "who": who, "t": tt, "x": x, "y": y, "speed": sp, "accel": ac,
                                    "step": st})

    # ------------------------------------------------------------------ scoring
    def play(self, first_server: str) -> MatchResult:
        games_to, best_of = self.fmt["games"], self.fmt["best_of"]
        sets_won = {"player": 0, "opponent": 0}
        set_scores: list[tuple[int, int, int | None]] = []
        server = first_server
        t = 0.0
        set_no = 0
        while max(sets_won.values()) <= best_of // 2:
            set_no += 1
            g = {"player": 0, "opponent": 0}
            game_no = 0
            tb_loser_pts = None
            while True:
                game_no += 1
                tiebreak = g["player"] == games_to and g["opponent"] == games_to
                pts = {"player": 0, "opponent": 0}
                k = 0
                tb_first = server
                while True:
                    k += 1
                    cur = server
                    if tiebreak:
                        cur = tb_first if ((k) // 2) % 2 == 0 else ("opponent" if tb_first == "player" else "player")
                    recv = "opponent" if cur == "player" else "player"
                    total = pts["player"] + pts["opponent"]
                    side = "deuce" if total % 2 == 0 else "ad"
                    sp, rp = pts[cur], pts[recv]
                    if tiebreak:
                        gs = f"{sp}-{rp}"
                        bp = False
                        press = sp + rp >= 8 or max(sp, rp) >= 5
                    else:
                        if sp >= 3 and rp >= 3:
                            gs = "deuce" if sp == rp else ("AD-40" if sp > rp else "40-AD")
                        else:
                            gs = f"{GAME_PTS[min(sp, 3)]}-{GAME_PTS[min(rp, 3)]}"
                        bp = rp >= 3 and rp - sp >= 1
                        press = bp or (sp >= 2 and rp >= 2)
                    ids = dict(point_id=f"{self.sid}-{self.S['player'].prof.pid}-{len(self.points) + 1:04d}",
                               set_no=set_no, game_no=game_no, point_in_game=k, is_tiebreak=bool(tiebreak),
                               break_point=bool(bp), pressure=bool(press), game_score=gs,
                               set_score=f"{g['player']}-{g['opponent']}")
                    row = self.play_point(cur, side, press, t, ids)
                    self.points.append(row)
                    t = row["t_end"] + self.r.uniform(18, 26)
                    pts[row["winner"]] += 1
                    a, b = pts["player"], pts["opponent"]
                    need = 7 if tiebreak else 4
                    if max(a, b) >= need and abs(a - b) >= 2:
                        gw = "player" if a > b else "opponent"
                        if tiebreak:
                            tb_loser_pts = min(a, b)
                        break
                g[gw] += 1
                if tiebreak:
                    server = "opponent" if tb_first == "player" else "player"
                else:
                    server = "opponent" if server == "player" else "player"
                a, b = g["player"], g["opponent"]
                if (max(a, b) >= games_to and abs(a - b) >= 2) or tiebreak:
                    break
                if (a + b) % 2 == 1:
                    t += 90.0
            sw = "player" if g["player"] > g["opponent"] else "opponent"
            sets_won[sw] += 1
            set_scores.append((g["player"], g["opponent"], tb_loser_pts))
            t += 120.0
        score = " ".join(f"{a}-{b}" + (f"({tb})" if tb is not None else "") for a, b, tb in set_scores)
        summary = dict(score=score, won=sets_won["player"] > sets_won["opponent"], sets_won=sets_won["player"],
                       sets_lost=sets_won["opponent"], games_won=sum(a for a, _, _ in set_scores),
                       games_lost=sum(b for _, b, _ in set_scores), n_points=len(self.points),
                       duration_min=round(t / 60.0, 1), distance_m=self.mv["distance"], hi_moves=self.mv["hi"],
                       max_speed_ms=self.mv["vmax"], court_time_min=self.mv["court_s"] / 60.0)
        return MatchResult(self.points, self.shots, self.tracks, self.squad_shots, summary)
