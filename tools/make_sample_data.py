"""Write the bundled sample CSVs (data/sample/) from the default seed.

The full simulated bundle is ~39 MB as CSV, so the sample is trimmed to stay under 10 MB:
three squad players (P01, P03, P05) with their full 42-day history; court tracking for P01's selected match only;
one raw IMU window per stroke type per player; floats rounded to 3 decimals.

Usage:  python tools/make_sample_data.py [--out data/sample]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import SETTINGS  # noqa: E402
from core.data_bundle import _plain, build_simulated_bundle  # noqa: E402

PLAYERS = ("P01", "P03", "P05")
TRACKED = "P01"


def make_sample(out: Path, seed: int = SETTINGS.simulation.default_seed) -> int:
    b = build_simulated_bundle(seed, "baseline")
    t = {k: _plain(v) for k, v in b.tables().items()}
    for name, df in t.items():
        if "player_id" in df.columns and name != "fusion_demo":
            t[name] = df[df["player_id"].astype(str).isin(PLAYERS)]
    t["opponents"] = t["opponents"][t["opponents"]["opponent_id"].isin(t["matches"]["opponent_id"])]
    t["tracking"] = t["tracking"][t["tracking"]["player_id"].astype(str) == TRACKED]
    ids = set(t["imu_windows"]["stroke_id"].astype(str))
    keep = (t["strokes"][t["strokes"]["stroke_id"].astype(str).isin(ids)]
            .groupby(["player_id", "stroke"]).head(1)["stroke_id"].astype(str))
    t["imu_windows"] = t["imu_windows"][t["imu_windows"]["stroke_id"].astype(str).isin(set(keep))]
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, df in t.items():
        p = out / f"{name}.csv"
        df.round(3).to_csv(p, index=False)
        total += p.stat().st_size
    meta = dict(b.meta)
    meta["sample_note"] = ("Trimmed sample: players P01, P03, P05; tracking for P01 only; one IMU window per stroke "
                           "type per player; floats rounded to 3 decimals.")
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "sample"))
    a = ap.parse_args()
    n = make_sample(Path(a.out))
    print(f"wrote {n / 1e6:.2f} MB to {a.out}")
