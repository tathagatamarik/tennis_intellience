"""DataBundle: the single shared dataset every page reads. Built once per configuration and cached."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from config.settings import load_thresholds
from core.schema import TABLE_SPECS
from core.sources import CSVSource, DataSource, SimulatedSource
from utils.data_validation import ValidationReport, validate_tables
from utils.helpers import frame_hash

TABLE_NAMES = tuple(TABLE_SPECS.keys())
BOOL_COLS = {"has_full_res", "won", "is_tiebreak", "first_serve_in", "break_point", "pressure", "is_return"}
CATEGORY_COLS = ("session_id", "player_id", "who", "stroke", "provenance", "point_id")


@dataclass
class DataBundle:
    meta: dict
    players: pd.DataFrame
    opponents: pd.DataFrame
    sessions: pd.DataFrame
    matches: pd.DataFrame
    points: pd.DataFrame
    shots: pd.DataFrame
    tracking: pd.DataFrame
    strokes: pd.DataFrame
    imu_windows: pd.DataFrame
    thermal: pd.DataFrame
    load_history: pd.DataFrame
    scenario_log: pd.DataFrame
    fusion_demo: pd.DataFrame
    validation: ValidationReport = field(default_factory=ValidationReport)

    @property
    def key(self) -> str:
        m = self.meta
        return f"{m['seed']}|{m['scenario']}|{m['format']}|{m.get('targets', '')}"

    @property
    def match_session_id(self) -> str:
        return str(self.meta["match_session_id"])

    def tables(self) -> dict[str, pd.DataFrame]:
        return {n: getattr(self, n) for n in TABLE_NAMES}

    def match_sessions(self) -> pd.DataFrame:
        return self.sessions[self.sessions["type"] == "match"].sort_values("day_index")

    def player_ids(self) -> list[str]:
        return self.players["player_id"].astype(str).tolist()

    def player_label(self, pid: str) -> str:
        row = self.players[self.players["player_id"] == pid]
        return f"{pid} - {row['name'].iloc[0]}" if len(row) else pid

    def player(self, pid: str) -> pd.Series:
        return self.players[self.players["player_id"] == pid].iloc[0]

    def memory_mb(self) -> float:
        return sum(df.memory_usage(deep=True).sum() for df in self.tables().values()) / 1e6

    def hash(self) -> str:
        return frame_hash(_plain(df) for df in self.tables().values())

    def export_csv(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, df in self.tables().items():
            _plain(df).to_csv(folder / f"{name}.csv", index=False)
        (folder / "meta.json").write_text(json.dumps(self.meta, default=str, indent=2), encoding="utf-8")
        return folder

    def csv_bytes(self) -> dict[str, bytes]:
        return {name: _plain(df).to_csv(index=False).encode("utf-8") for name, df in self.tables().items()}

    def export_zip(self, tables: tuple[str, ...] | None = None) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, b in self.csv_bytes().items():
                if tables is None or name in tables:
                    zf.writestr(f"{name}.csv", b)
            zf.writestr("meta.json", json.dumps(self.meta, default=str, indent=2))
        return buf.getvalue()


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(str)
    return out


def _optimise(df: pd.DataFrame) -> pd.DataFrame:
    for c in CATEGORY_COLS:
        if c in df.columns and len(df) > 20000:
            df[c] = df[c].astype("category")
    return df


def build_bundle(source: DataSource) -> DataBundle:
    """Assemble, type-normalise, validate and dtype-optimise the bundle from any DataSource."""
    tables = {}
    for name, spec in TABLE_SPECS.items():
        df = source.load_table(name)
        for c in BOOL_COLS & set(df.columns):
            df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
        tables[name] = df
    rep = validate_tables(tables, load_thresholds())
    tables = {k: _optimise(v) for k, v in tables.items()}
    return DataBundle(meta=source.load_meta(), validation=rep, **tables)


def build_simulated_bundle(seed: int = 42, scenario: str = "baseline", fmt: str | None = None,
                           targets: list[str] | None = None) -> DataBundle:
    return build_bundle(SimulatedSource(seed, scenario, fmt, targets))


def load_csv_bundle(folder: str | Path) -> DataBundle:
    return build_bundle(CSVSource(folder))
