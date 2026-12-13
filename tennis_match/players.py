"""The two players: one track per half of the court, then identities by shirt colour across points (players change
ends during a match, so 'near' and 'far' are not identities)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import COURT_LENGTH as L, NET_Y


def static_spots(people: pd.DataFrame, n_frames: int, cell: float = 0.6, share: float = 0.4) -> set:
    """Court cells occupied in most frames: umpire, line judges, ball kids standing still."""
    if people.empty:
        return set()
    c = (people["x"] // cell).astype(int).astype(str) + "_" + (people["y"] // cell).astype(int).astype(str)
    occ = people.assign(c=c).groupby("c")["frame"].nunique() / max(n_frames, 1)
    return set(occ[occ > share].index)


def track_players(people: pd.DataFrame, frames: np.ndarray, fps: float, max_speed: float = 9.0,
                  fill_s: float = 1.0) -> pd.DataFrame:
    """One position per frame for the near and the far player (court metres of the feet)."""
    frames = np.asarray(frames)
    spots = static_spots(people, len(frames))
    cell = 0.6
    if len(people):
        key = (people["x"] // cell).astype(int).astype(str) + "_" + (people["y"] // cell).astype(int).astype(str)
        people = people[~key.isin(spots)]
    out = []
    for side, sel in (("near", people["y"] < NET_Y - 0.3), ("far", people["y"] > NET_Y + 0.3)):
        p = people[sel]
        by = {f: g for f, g in p.groupby("frame")}
        home = np.array([5.485, -1.0 if side == "near" else L + 1.0])
        last, last_f = None, None
        rows = []
        for f in frames:
            g = by.get(f)
            if g is None or g.empty:
                continue
            xy = g[["x", "y"]].to_numpy()
            if last is None or (f - last_f) / fps > 2.0:
                # (re)start: the largest person on this half, preferring one near the baseline area
                h = (g["y2"] - g["y1"]).to_numpy()
                score = h - 5 * np.linalg.norm(xy - home, axis=1)
                j = int(np.argmax(score))
            else:
                d = np.linalg.norm(xy - last, axis=1)
                j = int(np.argmin(d))
                if d[j] > 1.0 + max_speed * (f - last_f) / fps:
                    continue
            r = g.iloc[j]
            rows.append((f, side, r["x"], r["y"], r["x1"], r["y1"], r["x2"], r["y2"], r["hist"]))
            last, last_f = xy[j], f
        df = pd.DataFrame(rows, columns=["frame", "side", "x", "y", "x1", "y1", "x2", "y2", "hist"])
        if df.empty:
            continue
        # smooth and fill short gaps
        full = pd.DataFrame({"frame": frames})
        df = full.merge(df, on="frame", how="left").assign(side=side)
        gap = int(fill_s * fps)
        for c in ("x", "y", "x1", "y1", "x2", "y2"):
            df[c] = df[c].interpolate(limit=gap, limit_area="inside")
            df[c] = df[c].rolling(5, center=True, min_periods=1).median()
        df["seen"] = df["hist"].notna()
        out.append(df[df["x"].notna()])
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["frame", "side", "x", "y"])
    res["t"] = res["frame"] / fps
    return res


def at(tracks: pd.DataFrame, side: str, t: float) -> np.ndarray | None:
    """Position of the near or far player at time t (nearest tracked frame within 0.5 s)."""
    g = tracks[tracks["side"] == side]
    if g.empty:
        return None
    i = int(np.argmin(np.abs(g["t"].to_numpy() - t)))
    if abs(g["t"].iloc[i] - t) > 0.5:
        return None
    return g[["x", "y"]].iloc[i].to_numpy(float)


def identities(tracks: pd.DataFrame, point_of_frame: pd.Series) -> dict:
    """Map (point, side) -> 'A' / 'B' by shirt colour: in each point the near and far players are different people.

    point_of_frame: point number indexed by frame (frames outside points are NaN)."""
    seen = tracks[tracks["hist"].notna()].copy()
    if seen.empty:
        return {}
    seen["point"] = seen["frame"].map(point_of_frame)
    seen = seen[seen["point"].notna()]
    rows = []
    for (pt, side), g in seen.groupby(["point", "side"]):
        H = np.vstack(g["hist"].to_numpy())
        rows.append((pt, side, np.nanmean(H, axis=0)))
    if not rows:
        return {}
    X = np.vstack([r[2] for r in rows])
    X = np.nan_to_num(X)
    # two colour clusters: start from the first point's near and far players
    first = rows[0][0]
    c0 = next((r[2] for r in rows if r[0] == first and r[1] == "near"), X[0])
    c1 = next((r[2] for r in rows if r[0] == first and r[1] == "far"), X[-1])
    C = np.vstack([np.nan_to_num(c0), np.nan_to_num(c1)])
    assign = {}
    for _ in range(10):
        groups = {}
        for pt, side, h in rows:
            groups.setdefault(pt, {})[side] = np.nan_to_num(h)
        assign = {}
        for pt, g in groups.items():
            n, f = g.get("near"), g.get("far")
            if n is not None and f is not None:
                keep = np.linalg.norm(n - C[0]) + np.linalg.norm(f - C[1])
                swap = np.linalg.norm(n - C[1]) + np.linalg.norm(f - C[0])
                a = ("A", "B") if keep <= swap else ("B", "A")
                assign[(pt, "near")], assign[(pt, "far")] = a
            elif n is not None:
                assign[(pt, "near")] = "A" if np.linalg.norm(n - C[0]) <= np.linalg.norm(n - C[1]) else "B"
            elif f is not None:
                assign[(pt, "far")] = "B" if np.linalg.norm(f - C[1]) <= np.linalg.norm(f - C[0]) else "A"
        newC = []
        for lab in ("A", "B"):
            hs = [np.nan_to_num(h) for pt, side, h in rows if assign.get((pt, side)) == lab]
            newC.append(np.mean(hs, axis=0) if hs else C[len(newC)])
        newC = np.vstack(newC)
        if np.allclose(newC, C):
            break
        C = newC
    return assign
