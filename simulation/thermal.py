"""Surface-temperature (thermography) simulation per body region and side (dominant / non-dominant).

Tennis is asymmetric: the dominant arm and shoulder normally show a larger post-session response than the
non-dominant side. The simulator encodes this, so the app compares each player's side difference with their
own baseline instead of treating any left/right difference as unusual.
"""
from __future__ import annotations

import numpy as np

from core.schema import THERMAL_REGIONS

BASE_PRE = {"shoulder": 32.6, "elbow": 31.4, "forearm": 31.8, "lower_back": 32.9, "quadriceps": 31.9,
            "knee": 30.8, "calf": 31.2}
RESPONSE = {"shoulder": 0.9, "elbow": 0.6, "forearm": 1.0, "lower_back": 0.7, "quadriceps": 1.1, "knee": 0.6,
            "calf": 1.0}
DOMINANT_EXTRA = {"shoulder": 0.32, "elbow": 0.25, "forearm": 0.40, "lower_back": 0.12, "quadriceps": 0.0,
                  "knee": 0.0, "calf": 0.0}


def session_thermal(pid: str, session_id: str, date: str, day: int, load_rel: float, serve_rel: float, mods: dict,
                    rng: np.random.Generator) -> list[dict]:
    """load_rel: session load relative to a typical session (1 = typical); serve_rel: serve share relative to typical."""
    rows = []
    for region in THERMAL_REGIONS:
        pre = {s: BASE_PRE[region] + rng.normal(0, 0.18) for s in ("dominant", "non_dominant")}
        resp = RESPONSE[region] * (0.55 + 0.45 * load_rel)
        post = {}
        for s in ("dominant", "non_dominant"):
            extra = DOMINANT_EXTRA[region] * (0.6 + 0.4 * serve_rel if region == "shoulder" else 1.0) if s == "dominant" else 0.0
            if s == "dominant" and region == "shoulder":
                extra += mods["thermal_shoulder"]
            post[s] = pre[s] + resp + extra + rng.normal(0, 0.12)
        for s, o in (("dominant", "non_dominant"), ("non_dominant", "dominant")):
            rows.append({"player_id": pid, "session_id": session_id, "date": date, "day_index": day, "region": region,
                         "side": s, "pre_c": round(pre[s], 2), "post_c": round(post[s], 2),
                         "delta_c": round(post[s] - pre[s], 2), "side_diff_c": round(post[s] - post[o], 2),
                         "provenance": "simulated"})
    return rows
