"""Schema, bounds, consistency and plausibility checks for DataBundle tables. Never raises."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schema import END_TYPES, STROKES, TABLE_SPECS


@dataclass
class Check:
    name: str
    table: str
    passed: bool
    detail: str


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, table: str, passed: bool, detail: str = "") -> None:
        self.checks.append(Check(name, table, bool(passed), detail))

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ for c in self.checks])


_KIND_OK = {
    "str": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype),
    "float": lambda s: pd.api.types.is_numeric_dtype(s),
    "int": lambda s: pd.api.types.is_integer_dtype(s) or (pd.api.types.is_float_dtype(s) and np.all(np.mod(s.dropna(), 1) == 0)),
    "bool": lambda s: pd.api.types.is_bool_dtype(s) or set(pd.unique(s.dropna())) <= {0, 1, True, False},
    "date": lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_datetime64_any_dtype(s),
}
PROVENANCE = {"simulated", "video_derived", "algorithmic_estimate", "sensor_measured"}


def validate_tables(tables: dict[str, pd.DataFrame], thresholds: dict) -> ValidationReport:
    rep = ValidationReport()
    v = thresholds["validation"]
    for name, spec in TABLE_SPECS.items():
        df = tables.get(name)
        if df is None:
            rep.add("table present", name, False, "missing table")
            continue
        missing = [c for c in spec if c not in df.columns]
        rep.add("required columns", name, not missing, f"missing: {missing}" if missing else f"{len(spec)} columns")
        if df.empty or missing:
            continue
        bad = [c for c, kind in spec.items() if not _KIND_OK[kind](df[c])]
        rep.add("dtypes", name, not bad, f"unexpected dtype: {bad}" if bad else "ok")
        if "provenance" in df.columns:
            bad_p = set(df["provenance"].astype(str).unique()) - PROVENANCE
            rep.add("provenance values", name, not bad_p, f"unknown: {sorted(bad_p)}" if bad_p else "ok")

    tr = tables.get("tracking")
    if tr is not None and not tr.empty and {"x", "y", "speed_ms", "accel_ms2", "t"} <= set(tr.columns):
        oob = ((tr["x"] < v["x_min"]) | (tr["x"] > v["x_max"]) | (tr["y"] < v["y_min"]) | (tr["y"] > v["y_max"])).sum()
        rep.add("positions within court surround", "tracking", oob == 0, f"{int(oob)} rows out of bounds")
        fast = int((tr["speed_ms"] > v["max_speed_ms"]).sum())
        rep.add(f"speed <= {v['max_speed_ms']} m/s", "tracking", fast == 0, f"{fast} implausible rows")
        acc = int((tr["accel_ms2"].abs() > v["max_abs_accel_ms2"]).sum())
        rep.add(f"|accel| <= {v['max_abs_accel_ms2']} m/s^2", "tracking", acc == 0, f"{acc} implausible rows")
        nonmono = 0
        for _, g in tr.groupby(["player_id", "who", "point_id"], sort=False, observed=True):
            if not g["t"].is_monotonic_increasing:
                nonmono += 1
        rep.add("monotonic timestamps per point", "tracking", nonmono == 0, f"{nonmono} tracks not monotonic")
        nan_rows = int(tr[["x", "y"]].isna().any(axis=1).sum())
        rep.add("no missing positions", "tracking", nan_rows == 0, f"{nan_rows} rows with NaN")

    pts, sh = tables.get("points"), tables.get("shots")
    if pts is not None and not pts.empty:
        bad_end = set(pts["end_type"].astype(str)) - set(END_TYPES)
        rep.add("point end types valid", "points", not bad_end, f"unknown: {sorted(bad_end)}" if bad_end else "ok")
        fast = int((pts["serve_speed_kmh"] > v["max_serve_kmh"]).sum())
        rep.add(f"serve speed <= {v['max_serve_kmh']} km/h", "points", fast == 0, f"{fast} rows")
        if sh is not None and not sh.empty:
            n_in = sh[sh["result"].astype(str) != "fault"].groupby("point_id", observed=True).size()
            rl = pts.set_index("point_id")["rally_length"]
            common = rl.index.intersection(n_in.index)
            mism = int((rl.loc[common] != n_in.loc[common]).sum())
            rep.add("rally length = shots in point", "points", mism == 0, f"{mism} points disagree")
            bad_s = set(sh["stroke"].astype(str)) - set(STROKES)
            rep.add("stroke types valid", "shots", not bad_s, f"unknown: {sorted(bad_s)}" if bad_s else "ok")
    m = tables.get("matches")
    if m is not None and not m.empty and pts is not None and not pts.empty:
        n = pts.groupby(["session_id", "player_id"], observed=True).size()
        mm = m.set_index(["session_id", "player_id"])["n_points"]
        mism = int((mm.reindex(n.index) != n).sum())
        rep.add("match point counts consistent", "matches", mism == 0, f"{mism} matches disagree")
    pl, st = tables.get("players"), tables.get("strokes")
    if pl is not None and st is not None and not st.empty:
        unknown = set(st["player_id"].astype(str)) - set(pl["player_id"].astype(str))
        rep.add("stroke players exist", "strokes", not unknown, f"unknown: {sorted(unknown)[:5]}" if unknown else "ok")
    return rep
