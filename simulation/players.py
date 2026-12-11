"""Squad and opponent profiles: playing style -> point-model parameters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simulation.rng import child_rng

# Squad roster: fixed identities, styles chosen so every scenario has a natural target.
SQUAD = [
    ("P01", "A. Moreau", "R", "two-handed", "aggressive_baseliner"),
    ("P02", "K. Tanaka", "R", "two-handed", "counterpuncher"),
    ("P03", "L. Novak", "R", "one-handed", "big_server"),
    ("P04", "S. Okafor", "L", "two-handed", "aggressive_baseliner"),
    ("P05", "M. Rossi", "R", "two-handed", "big_server"),
    ("P06", "J. Lindqvist", "R", "one-handed", "all_court"),
    ("P07", "D. Haddad", "R", "two-handed", "counterpuncher"),
    ("P08", "T. Mensah", "L", "two-handed", "all_court"),
]
STYLES = ("aggressive_baseliner", "counterpuncher", "big_server", "all_court")

# Style templates (means); individual variation is drawn around them.
STYLE = {
    "aggressive_baseliner": dict(first_in=0.61, serve_kmh=182, ace=0.07, ue_fh=0.060, ue_bh=0.072, win_fh=0.075,
                                 win_bh=0.040, aggression=1.15, net=0.06, move=5.6, endurance=0.75),
    "counterpuncher": dict(first_in=0.67, serve_kmh=168, ace=0.035, ue_fh=0.046, ue_bh=0.052, win_fh=0.040,
                           win_bh=0.030, aggression=0.85, net=0.03, move=6.0, endurance=0.88),
    "big_server": dict(first_in=0.58, serve_kmh=198, ace=0.13, ue_fh=0.068, ue_bh=0.082, win_fh=0.070,
                       win_bh=0.035, aggression=1.10, net=0.10, move=5.3, endurance=0.70),
    "all_court": dict(first_in=0.63, serve_kmh=180, ace=0.08, ue_fh=0.060, ue_bh=0.068, win_fh=0.060,
                      win_bh=0.045, aggression=1.0, net=0.18, move=5.7, endurance=0.78),
}


@dataclass
class Profile:
    pid: str
    name: str
    hand: str
    backhand: str
    style: str
    rating: float
    first_in: float
    second_in: float
    serve_kmh: float
    ace: float
    ue_fh: float
    ue_bh: float
    win_fh: float
    win_bh: float
    aggression: float
    net: float
    move: float            # maximum court-movement speed (m/s)
    endurance: float       # 0..1, higher = slower within-match fatigue
    composure: float       # 0..1, higher = smaller pressure effect
    serve_mix: dict = field(default_factory=dict)   # side -> {wide, body, T}
    cross_share: float = 0.52
    fh_runaround: float = 0.6   # metres the player shifts to hit forehands
    age: int = 22
    height_cm: float = 185.0
    mass_kg: float = 78.0
    is_squad: bool = True


def _profile(seed: int, pid: str, name: str, hand: str, bh: str, style: str, is_squad: bool) -> Profile:
    r = child_rng(seed, "profile", pid)
    s = STYLE[style]
    j = lambda m, sd: float(m * (1 + r.normal(0, sd)))  # noqa: E731
    mix_deuce = r.dirichlet([4, 2, 4]) if style != "big_server" else r.dirichlet([5, 1.5, 5])
    mix_ad = r.dirichlet([4, 2, 4])
    rating = float(np.clip(r.normal(1500 if is_squad else 1480, 60), 1300, 1700))
    p = Profile(
        pid=pid, name=name, hand=hand, backhand=bh, style=style, rating=rating,
        first_in=float(np.clip(j(s["first_in"], 0.04), 0.5, 0.75)), second_in=float(np.clip(r.normal(0.915, 0.02), 0.85, 0.97)),
        serve_kmh=j(s["serve_kmh"], 0.03), ace=float(np.clip(j(s["ace"], 0.15), 0.01, 0.2)),
        ue_fh=j(s["ue_fh"], 0.10), ue_bh=j(s["ue_bh"], 0.10) * (1.08 if bh == "one-handed" else 1.0),
        win_fh=j(s["win_fh"], 0.10), win_bh=j(s["win_bh"], 0.10), aggression=j(s["aggression"], 0.05),
        net=float(np.clip(j(s["net"], 0.2), 0.0, 0.35)), move=float(np.clip(j(s["move"], 0.03), 4.8, 6.6)),
        endurance=float(np.clip(j(s["endurance"], 0.06), 0.5, 0.98)), composure=float(np.clip(r.beta(6, 3), 0.3, 0.95)),
        serve_mix={"deuce": dict(zip(("wide", "body", "T"), np.round(mix_deuce, 3))),
                   "ad": dict(zip(("wide", "body", "T"), np.round(mix_ad, 3)))},
        cross_share=float(np.clip(r.normal(0.52, 0.05), 0.4, 0.65)), fh_runaround=float(np.clip(r.normal(0.6, 0.25), 0, 1.3)),
        age=int(r.integers(17, 27)), height_cm=float(np.round(r.normal(187 if style == "big_server" else 182, 5), 1)),
        is_squad=is_squad,
    )
    p.mass_kg = float(np.round(22.5 * (p.height_cm / 100) ** 2 + r.normal(0, 3), 1))
    return p


def squad(seed: int) -> list[Profile]:
    return [_profile(seed, pid, nm, h, bh, st, True) for pid, nm, h, bh, st in SQUAD]


def opponent(seed: int, oid: str) -> Profile:
    r = child_rng(seed, "opponent_identity", oid)
    style = STYLES[int(r.integers(0, len(STYLES)))]
    hand = "L" if r.random() < 0.15 else "R"
    bh = "one-handed" if r.random() < 0.2 else "two-handed"
    return _profile(seed, oid, f"Opponent {oid[-3:]}", hand, bh, style, False)
