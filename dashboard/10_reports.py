"""Reports: player and squad report generation (PDF plus CSV) with a preview."""
from __future__ import annotations

import streamlit as st

from core import state
from reports.pdf_base import REPORT_DISCLAIMER
from reports.player_report import build_player_report
from reports.squad_report import build_squad_report


def preview(rep) -> None:
    st.markdown(f"### {rep.title}")
    st.caption(REPORT_DISCLAIMER)
    for sec, blocks in rep.sections.items():
        st.markdown(f"#### {sec}")
        for blk in blocks:
            if blk[0] == "h":
                st.markdown(f"**{blk[1]}**")
            elif blk[0] == "p":
                st.markdown(blk[1])
            elif blk[0] == "kv":
                st.markdown("  \n".join(f"{k}: **{v}**" for k, v in blk[1]))
            elif blk[0] == "table":
                st.dataframe(blk[1], hide_index=True, width="stretch")


def _log(kind, subject, key, name, n):
    try:
        from core.persistence import log_report
        log_report(kind, subject, key, name, n)
    except Exception:
        pass


def body(b, f):
    T, S = state.thresholds(), state.scoring()
    kind = st.radio("Report type", ["Player report", "Squad report"], horizontal=True, key="rp_kind")
    if kind == "Player report":
        st.caption(f"Player {f.player_id}, match {f.match_id} (change in the sidebar).")
        rep = build_player_report(b, f.player_id, f.match_id, T, S, monitoring=state.monitoring(),
                                  cards=state.scorecards(), recs=state.recommendations())
        subject, sid = f.player_id, f.match_id
    else:
        rep = build_squad_report(b, b.match_session_id, T, S, squad=state.squad_matches(), monitoring=state.monitoring(),
                                 movement=state.movement(), recs=state.recommendations())
        subject, sid = "squad", b.match_session_id
    stem = f"{kind.split()[0].lower()}_report_{subject}_{sid}_seed{b.meta['seed']}_{b.meta['scenario']}"
    pdf, csv = rep.to_pdf(), rep.to_csv()
    c1, c2 = st.columns(2)
    if c1.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", key="rp_pdf", type="primary"):
        _log(kind, subject, b.key, f"{stem}.pdf", len(pdf))
    if c2.download_button("Download CSV", csv, f"{stem}.csv", "text/csv", key="rp_csv"):
        _log(kind, subject, b.key, f"{stem}.csv", len(csv))
    st.caption(f"PDF {len(pdf) / 1024:.0f} KB | CSV {len(csv) / 1024:.0f} KB")
    st.divider()
    preview(rep)
    with st.expander("Report history (data/app.db)"):
        try:
            from core.persistence import read_table
            st.dataframe(read_table("report_history"), hide_index=True, width="stretch")
        except Exception as exc:
            st.caption(f"Persistence unavailable: {exc}")


state.page("Reports", body, "Player and squad reports with separated observed, algorithmic and interpretation sections")
