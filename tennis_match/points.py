"""From ball contacts to shots, serves and points.

A stretch of ball in play (no pause of more than 2 s) is one serve attempt. In it the shots alternate between the
two halves of the court. Contacts the camera missed are filled in from that structure: a ball that bounces on a
player's own half after he or she sent it away must have been hit back by the opponent; a stretch that starts with
a bounce in a service box started with a serve from the other half. Filled-in shots are marked "inferred".

Calls: in, out, or close (within the uncertainty of the bounce position, 15 cm); close balls count as in and are
listed so the coach can check them on video. A point ends with an ace or unreturned serve, a ball not returned, an
error (net, long, wide), or a double fault; when the end cannot be seen it is "unclear".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import CENTER_X, COURT_LENGTH as L, FAR_SERVICE_Y, NEAR_SERVICE_Y, NET_Y, SINGLES_X0, SINGLES_X1

CLOSE_M = 0.15
SHOT_COLS = ["attempt", "shot_no", "side", "t", "kind", "hit_x", "hit_y", "hit_z", "hit_speed", "inferred",
             "land_t", "land_x", "land_y", "call", "err", "net", "second_bounce"]
POINT_COLS = ["point", "att_first", "att_last", "t0", "t1", "server_side", "first_in", "second_in", "double_fault", "shots", "winner_side",
              "how", "err", "last_side", "confidence"]


def side_of(y: float) -> str:
    return "near" if y < NET_Y else "far"


def other(side: str) -> str:
    return "far" if side == "near" else "near"


def windows(path: pd.DataFrame, gap_s: float = 2.0, min_pts: int = 6) -> list[tuple[float, float]]:
    if path.empty:
        return []
    t = path["t"].to_numpy(float)
    cut = np.r_[0, np.flatnonzero(np.diff(t) > gap_s) + 1, len(t)]
    return [(t[a], t[b - 1]) for a, b in zip(cut[:-1], cut[1:]) if b - a >= min_pts]


def _player(tracks, side, t, fallback_y):
    from tennis_match.players import at
    p = at(tracks, side, t) if tracks is not None and len(tracks) else None
    return p if p is not None else np.array([CENTER_X, fallback_y])


def toss_side(first: pd.DataFrame, tracks: pd.DataFrame | None) -> str | None:
    """The server: the player nearest to where the ball first appears (the toss goes up above the server)."""
    if tracks is None or tracks.empty or first.empty or "x1" not in tracks:
        return None
    best, side_best = np.inf, None
    for side in ("near", "far"):
        g = tracks[(tracks["side"] == side) & tracks["frame"].isin(first["frame"])]
        if g.empty:
            continue
        r = g.iloc[0]
        w, h = r.x2 - r.x1, r.y2 - r.y1
        u, v = first["u"].iloc[0], first["v"].iloc[0]
        dx = max(r.x1 - 0.5 * w - u, 0, u - (r.x2 + 0.5 * w))
        dy = max(r.y1 - 1.0 * h - v, 0, v - r.y2)
        d = np.hypot(dx, dy) / max(h, 1)
        if d < best:
            best, side_best = d, side
    return side_best if best < 3 else None


def serve_box(server_x: float, server_side: str) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) of the box the serve must land in: diagonally opposite the server."""
    x0, x1 = (SINGLES_X0, CENTER_X) if server_x > CENTER_X else (CENTER_X, SINGLES_X1)
    if server_side == "near":
        return x0, x1, NET_Y, FAR_SERVICE_Y
    return x0, x1, NEAR_SERVICE_Y, NET_Y


def call(x: float, y: float, box: tuple[float, float, float, float]) -> tuple[str, str]:
    """('in' / 'out' / 'close', error kind for out balls: long, wide, long and wide)."""
    x0, x1, y0, y1 = box
    dx = min(x - x0, x1 - x)                 # positive inside
    dy = min(y - y0, y1 - y)
    inside = min(dx, dy)
    if abs(inside) < CLOSE_M:
        return "close", ""
    if inside > 0:
        return "in", ""
    long_ = dy < 0
    wide = dx < 0
    return "out", "long and wide" if long_ and wide else ("long" if long_ else "wide")


def rally_box(hitter_side: str) -> tuple[float, float, float, float]:
    return (SINGLES_X0, SINGLES_X1, NET_Y, L) if hitter_side == "near" else (SINGLES_X0, SINGLES_X1, 0.0, NET_Y)


def ends_at_net(win: pd.DataFrame, cam, margin_px: float = 12.0) -> bool:
    """The ball was last seen between the bottom and the top of the net in the image (it stopped in the net)."""
    from core.schema import COURT_WIDTH as W
    if win.empty:
        return False
    u, v = win["u"].iloc[-1], win["v"].iloc[-1]
    x = np.linspace(-0.9, W + 0.9, 30)
    bottom = cam.project(np.c_[x, np.full(30, NET_Y), np.zeros(30)])
    top = cam.project(np.c_[x, np.full(30, NET_Y), np.full(30, 0.914)])
    if not (bottom[:, 0].min() - margin_px <= u <= bottom[:, 0].max() + margin_px):
        return False
    vb, vt = np.interp(u, bottom[:, 0], bottom[:, 1]), np.interp(u, top[:, 0], top[:, 1])
    return vt - margin_px <= v <= vb + margin_px


def build(ev: pd.DataFrame, path: pd.DataFrame, tracks: pd.DataFrame | None, fps: float,
          cam=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (shots, points)."""
    shots = []
    for a, (w0, w1) in enumerate(windows(path)):
        e = ev[(ev["t"] >= w0 - 0.6) & (ev["t"] <= w1 + 0.6)].sort_values("t")
        cur = []                                   # shots of this attempt (dicts)

        def new_shot(side, t, kind="rally", x=np.nan, y=np.nan, z=np.nan, sp=np.nan, inferred=False):
            if np.isnan(x):
                p = _player(tracks, side, t, -1.0 if side == "near" else L + 1.0)
                x, y = p
            cur.append({"attempt": a, "shot_no": len(cur) + 1, "side": side, "t": t, "kind": kind, "hit_x": x,
                        "hit_y": y, "hit_z": z, "hit_speed": sp, "inferred": inferred, "land_t": np.nan,
                        "land_x": np.nan, "land_y": np.nan, "call": "", "err": "", "net": False,
                        "second_bounce": False})

        for r in e.itertuples():
            if r.type == "hit":
                s = ("near" if r.vy > 0 else "far") if np.isfinite(r.vy) and r.vy != 0 else side_of(r.y)
                if cur and cur[-1]["side"] == s:
                    last = cur[-1]
                    if r.t - last["t"] < 0.5 or np.isnan(last["land_t"]):
                        continue                     # the same contact, or the ball never crossed: ignore
                    # the ball came back to this side and was hit again: the opponent's shot was missed
                    new_shot(other(s), (last["land_t"] + r.t) / 2, inferred=True)
                p = _player(tracks, s, r.t, np.nan)
                ok_z = r.z if 0.0 <= r.z <= 3.6 else np.nan
                if np.isfinite(p[1]):
                    new_shot(s, r.t, x=p[0], y=p[1], z=ok_z, sp=r.speed if np.isfinite(ok_z) else np.nan)
                else:
                    new_shot(s, r.t, x=r.x, y=r.y, z=ok_z, sp=r.speed if np.isfinite(ok_z) else np.nan)
            elif r.type == "bounce":
                s = side_of(r.y)
                if not cur:
                    new_shot(other(s), r.t - 0.6, kind="serve", inferred=True)
                sh = cur[-1]
                if s == sh["side"]:
                    if np.isnan(sh["land_t"]) and r.t - sh["t"] < 0.4:
                        continue                     # a bounce just after the hit on the hitter's side: noise
                    # bounced on the hitter's own half: the opponent hit it back and we missed that hit
                    t_hit = (sh["land_t"] + r.t) / 2 if not np.isnan(sh["land_t"]) else (sh["t"] + r.t) / 2
                    new_shot(other(s), t_hit, inferred=True)
                    sh = cur[-1]
                if np.isnan(sh["land_t"]):
                    sh.update(land_t=r.t, land_x=r.x, land_y=r.y)
                elif r.t - sh["land_t"] > 0.2:
                    sh["second_bounce"] = True
            elif r.type == "net" and cur:
                if np.isnan(cur[-1]["land_t"]):
                    cur[-1]["net"] = True
        if cur and np.isnan(cur[-1]["land_t"]) and not cur[-1]["net"] and cam is not None:
            cur[-1]["net"] = ends_at_net(path[(path["t"] >= w0) & (path["t"] <= w1)], cam)
        if not cur:
            srv = toss_side(path[(path["t"] >= w0) & (path["t"] <= w0 + 0.2)], tracks)
            if srv is not None and cam is not None and ends_at_net(path[(path["t"] >= w0) & (path["t"] <= w1)], cam):
                new_shot(srv, w0 + 0.8, kind="serve", inferred=True)
                cur[-1]["net"] = True
        if not cur:
            continue
        srv = toss_side(path[(path["t"] >= w0) & (path["t"] <= w0 + 0.2)], tracks)
        if srv is not None and cur[0]["side"] != srv:
            # the serve itself was not seen: add it before the first contact
            first = cur[0]
            cur.insert(0, {})
            cur.pop(0)
            new_shot(srv, max(w0, first["t"] - 0.5), kind="serve", inferred=True)
            cur.insert(0, cur.pop())
        cur[0]["kind"] = "serve"
        for k, sh in enumerate(cur):
            sh["shot_no"] = k + 1
            if k == 1:
                sh["kind"] = "return"
            if sh["net"]:
                sh.update(call="out", err="net")
            elif not np.isnan(sh["land_t"]):
                box = serve_box(sh["hit_x"], sh["side"]) if sh["kind"] == "serve" else rally_box(sh["side"])
                c, er = call(sh["land_x"], sh["land_y"], box)
                sh.update(call=c, err=er)
        shots += cur
    shots = pd.DataFrame(shots, columns=SHOT_COLS)
    return shots, _points(shots)


def _attempt_outcome(g: pd.DataFrame) -> tuple[str, str, str, str]:
    """(winner side, how, error kind, confidence) for one attempt."""
    last = g.iloc[-1]
    serve_only = len(g) == 1
    if last["call"] == "out":
        how = "fault" if serve_only else "error"
        return other(last["side"]), how, last["err"], "high" if not last["inferred"] else "medium"
    if last["call"] in ("in", "close"):
        conf = "medium" if last["call"] == "close" or last["inferred"] else "high"
        return last["side"], "ace or unreturned serve" if serve_only else "not returned", "", conf
    return "", "unclear", "", "low"


def _points(shots: pd.DataFrame) -> pd.DataFrame:
    if shots.empty:
        return pd.DataFrame(columns=POINT_COLS)
    att = []
    for a, g in shots.groupby("attempt", sort=True):
        g = g.sort_values("shot_no")
        w, how, err, conf = _attempt_outcome(g)
        sx = g.iloc[0]["hit_x"]
        att.append({"attempt": a, "server_half": np.sign(sx - CENTER_X) if np.isfinite(sx) else 0.0, "t0": g["t"].min(), "t1": g["land_t"].max() if g["land_t"].notna().any() else g["t"].max(),
                    "server_side": g.iloc[0]["side"], "n": len(g), "winner": w, "how": how, "err": err, "conf": conf,
                    "last_side": g.iloc[-1]["side"]})
    pts, i = [], 0
    while i < len(att):
        a = att[i]
        rec = {"att_first": a["attempt"], "t0": a["t0"], "server_side": a["server_side"], "first_in": a["how"] != "fault", "second_in": np.nan,
               "double_fault": False}
        final = a
        nxt = att[i + 1] if i + 1 < len(att) else None
        # a second serve: same server, same half of the baseline (a new point switches between deuce and ad side)
        again = (nxt is not None and nxt["server_side"] == a["server_side"] and nxt["t0"] - a["t1"] < 20
                 and (a["server_half"] == 0 or nxt["server_half"] == 0 or a["server_half"] == nxt["server_half"]))
        if again and a["n"] == 1 and a["how"] in ("unclear", "ace or unreturned serve"):
            a["how"] = "fault"                         # served again from the same place: the first one was a fault
        if a["how"] == "fault" and again:
            final = att[i + 1]
            rec["second_in"] = final["how"] != "fault"
            if final["how"] == "fault":
                rec["double_fault"] = True
            i += 1
        i += 1
        how = "double fault" if rec["double_fault"] else final["how"]
        winner = final["winner"]
        if how == "fault":                         # a single fault with no second serve seen
            how, winner = "unclear", ""
        rec.update(att_last=final["attempt"], t1=final["t1"], shots=final["n"], winner_side=winner, how=how, err=final["err"],
                   last_side=final["last_side"], confidence=final["conf"] if how != "unclear" else "low")
        pts.append(rec)
    out = pd.DataFrame(pts)
    out.insert(0, "point", np.arange(1, len(out) + 1))
    return out[POINT_COLS]
