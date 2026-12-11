"""DataSource interface and implementations (simulated, CSV).

A source returns whole tables by name (see core/schema.TABLE_SPECS) plus a metadata dict. A future DeviceSource
(wrist IMU export, tracking-system export, thermal camera software, match-charting / event feed) implements the
same two methods; nothing downstream changes.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from core.schema import TABLE_SPECS


class DataSource(ABC):
    @abstractmethod
    def load_meta(self) -> dict: ...

    @abstractmethod
    def load_table(self, name: str) -> pd.DataFrame: ...


class _DictSource(DataSource):
    def __init__(self, tables: dict[str, pd.DataFrame], meta: dict):
        self._t, self._meta = tables, meta

    def load_meta(self) -> dict:
        return dict(self._meta)

    def load_table(self, name: str) -> pd.DataFrame:
        df = self._t.get(name)
        return df.copy() if df is not None else pd.DataFrame(columns=list(TABLE_SPECS[name]))


class SimulatedSource(_DictSource):
    """Generates the full dataset once from (seed, scenario, format, targets)."""

    def __init__(self, seed: int = 42, scenario: str = "baseline", fmt: str | None = None,
                 targets: list[str] | None = None):
        from simulation.generate import generate_dataset  # simulation only behind this boundary

        tables = generate_dataset(seed, scenario, fmt, targets)
        meta = tables.pop("meta").iloc[0].to_dict()
        super().__init__(tables, meta)


class CSVSource(_DictSource):
    """Reads a folder written by DataBundle.export_csv (one CSV per table + meta.json)."""

    STR_COLS = ("player_id", "session_id", "opponent_id", "point_id", "shot_id", "stroke_id", "serve_target",
                "direction", "depth", "baseline_flags", "parameters")

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        tables = {}
        for name in TABLE_SPECS:
            f = folder / f"{name}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f, dtype={c: str for c in self.STR_COLS}, keep_default_na=True)
            for c in self.STR_COLS:
                if c in df.columns:
                    df[c] = df[c].fillna("")
            tables[name] = df
        super().__init__(tables, meta)
