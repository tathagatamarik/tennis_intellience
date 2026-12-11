"""Report content model rendered to PDF (fpdf2), CSV and the in-app preview from the same structure.

Sections are kept separate: Observed / simulated data, Algorithmic estimates, Interpretation & recommendations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from reports.pdf_base import REPORT_DISCLAIMER, SECTIONS, ReportPDF


@dataclass
class Report:
    title: str
    meta: dict
    sections: dict[str, list[tuple]] = field(default_factory=lambda: {s: [] for s in SECTIONS})
    csv_tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, section: str, kind: str, *payload) -> None:
        self.sections[section].append((kind, *payload))

    def to_pdf(self) -> bytes:
        pdf = ReportPDF(self.title, self.meta)
        pdf.h1(self.title)
        pdf.para(REPORT_DISCLAIMER, size=8, italic=True)
        for sec in SECTIONS:
            pdf.section(sec)
            for block in self.sections[sec]:
                kind = block[0]
                if kind == "h":
                    pdf.h2(block[1])
                elif kind == "p":
                    pdf.para(block[1])
                elif kind == "kv":
                    pdf.kv(block[1])
                elif kind == "table":
                    pdf.table(block[1], max_rows=block[2] if len(block) > 2 else 40)
        return pdf.output_bytes()

    def to_csv(self) -> bytes:
        parts = []
        for name, df in self.csv_tables.items():
            d = df.copy()
            d.insert(0, "table", name)
            parts.append(d)
        out = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
        return out.to_csv(index=False).encode("utf-8")


def fmt(v, nd: int = 1, unit: str = "") -> str:
    if isinstance(v, str):
        return v
    try:
        if v is None or not np.isfinite(float(v)):
            return "n/a"
        return f"{float(v):,.{nd}f}{(' ' + unit) if unit else ''}"
    except (TypeError, ValueError):
        return str(v)
