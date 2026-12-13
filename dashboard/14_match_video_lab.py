"""Match Video Lab: a whole singles match (or parts of it) from one fixed camera behind a baseline.

Steps: choose a source, mark court points (and the net top), detect the players and the ball, then read the coach
summary in plain language, serve and return, rallies and shot placement, movement, and the list of points (with
corrections and clips). Videos longer than 5 minutes are processed in the background on this computer, in chunks
that survive a restart; a match can be built from several files (sets or 15-minute parts).
"""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import state
from tennis_match import analysis as AN
from tennis_match import charts as CH
from tennis_match import court as CT
from tennis_match import jobs
from tennis_match.detect import DetectConfig, detect_frames, synthetic_frames, video_frames
from tennis_match.insights import GLOSSARY

K = "mv_"
SOURCES = ["Demo match (synthetic, 3 min)", "Video file on this computer", "Upload a video (up to 4 GB)", "Saved match"]
DEMO_S = 180.0
IN_PAGE_MAX_MIN = 5.0
GRID_PX = 12


def ss(key, default=None):
    return st.session_state.get(K + key, default)


def put(key, value):
    st.session_state[K + key] = value


def reset(**kw):
    for k in ("cal", "det", "result", "edits", "project"):
        put(k, None)
    for k, v in kw.items():
        put(k, v)


@st.cache_resource(show_spinner="Building the synthetic match...")
def demo_match():
    from tennis_match.synthetic import simulate
    return simulate(DEMO_S, seed=5)


def frame_at(t: float) -> np.ndarray | None:
    if ss("kind") == "demo":
        m = demo_match()
        return m.frame(int(t * m.fps))
    path = ss("video")
    if not path or not Path(path).exists():
        return None
    import cv2
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def jpeg_uri(img: np.ndarray, quality: int = 80) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


# ---------- 1. source ----------

def source_step() -> None:
    src = st.radio("Source", SOURCES, key=K + "src")
    if src == SOURCES[0]:
        m = demo_match()
        if ss("kind") != "demo":
            reset(kind="demo", video=None, duration=m.duration, fps=m.fps, frame_size=(m.cam.w, m.cam.h),
                  points=dict(m.marked), names={"A": "Player A", "B": "Player B"})
        st.caption("A simulated singles match filmed from behind and above one baseline: serves (with faults), rallies, "
                   "net approaches, errors and balls not returned. The true ball path and every hit, bounce and point "
                   "result are known, so the page also shows how accurate the analysis was. Real footage is harder "
                   "(blur, light, crowds), so treat the demo accuracy as an upper bound.")
    elif src == SOURCES[1]:
        p = st.text_input("Full path of the match video", key=K + "path", placeholder="D:/tennis/2026-12-14_final.mp4")
        if p.strip():
            set_video(p.strip().strip('"'))
    elif src == SOURCES[2]:
        st.caption("For a whole match, 'Video file on this computer' is faster (nothing is copied). Uploads suit "
                   "15-minute parts: process each one and add it to the same match in step 3.")
        up = st.file_uploader("Video (mp4 / mov / avi / mkv)", type=["mp4", "mov", "avi", "mkv", "m4v"], key=K + "up")
        if up is not None:
            path = Path(tempfile.gettempdir()) / f"mv_{abs(hash((up.name, up.size)))}{Path(up.name).suffix}"
            if not path.exists():
                with open(path, "wb") as fh:                 # copy in blocks, not all at once in memory
                    up.seek(0)
                    while True:
                        block = up.read(64 * 1024 * 1024)
                        if not block:
                            break
                        fh.write(block)
            set_video(str(path))
    else:
        for f in [f for f in jobs.list_folders() if jobs.is_running(f)]:
            pr = jobs.read_progress(f)
            st.info(f"Still processing {f.name} ({pr.get('part', '')}): {pr.get('done_min', 0):.1f} of "
                    f"{pr.get('total_min', 0):.1f} min. Progress is in step 3.")
        projects = jobs.list_projects()
        if not projects:
            st.info("No saved matches yet. Process a video in step 3.")
            return
        pick = st.selectbox("Saved match", projects, format_func=lambda p: p.name, key=K + "proj")
        if st.button("Open", key=K + "open"):
            open_project(pick)
            st.success(f"Opened {pick.name}.")


def set_video(path: str) -> None:
    from computer_vision.video_io import video_info
    if not Path(path).is_file():
        st.error("File not found. Check the path (in File Explorer: Shift + right-click, Copy as path).")
        return
    try:
        info = video_info(path)
    except Exception as exc:
        st.error(f"The video could not be opened: {exc}")
        return
    if ss("video") != path:
        reset(kind="video", video=path, duration=info.duration_s, fps=info.fps, frame_size=(info.width, info.height),
              points={}, names={"A": "Player A", "B": "Player B"})
    st.caption(f"{info.width} x {info.height} px, {info.fps:.1f} fps, {info.duration_s / 60:.1f} min")
    if info.fps < 24:
        st.warning("Below 24 frames per second the ball moves too far between frames; 25-60 fps works much better.")


def open_project(p: Path) -> None:
    pr = jobs.load_project(p)
    meta = pr["meta"]
    video = meta.get("video", "")
    reset(kind="video", video=video if video and Path(video).exists() else None,
          duration=float(pr["det"]["t"].max()) if len(pr["det"]) else 0.0, fps=float(meta.get("fps", 25)),
          frame_size=tuple(meta.get("frame_size", (1280, 720))),
          points={**pr["cal"].points, **pr["cal"].net_points}, names=meta.get("names", {"A": "Player A", "B": "Player B"}))
    put("cal", pr["cal"])
    put("det", pr["det"])
    put("edits", pr["edits"])
    put("project", str(p))


# ---------- 2. calibration ----------

def _selected_pixel(state_):
    sel = (state_ or {}).get("selection", {}) if isinstance(state_, dict) else getattr(state_, "selection", {}) or {}
    boxes = sel.get("box", []) if isinstance(sel, dict) else []
    if boxes:
        return float(np.mean(boxes[-1]["x"])), float(np.mean(boxes[-1]["y"]))
    pts = [q for q in (sel.get("points", []) if isinstance(sel, dict) else []) if q.get("curve_number", 1) == 1]
    if pts:
        return float(np.mean([q["x"] for q in pts])), float(np.mean([q["y"] for q in pts]))
    return None


def _on_click():
    px = _selected_pixel(st.session_state.get(K + "clickfig"))
    name = st.session_state.get(K + "lm")
    if px is None or not name:
        return
    marked = dict(ss("points", {}))
    marked[name] = (round(px[0], 1), round(px[1], 1))
    put("points", marked)
    order = st.session_state.get(K + "lm_order", [])
    if name in order:
        nxt = [n for n in order[order.index(name) + 1:] + order[:order.index(name)] if n not in marked]
        if nxt:
            st.session_state[K + "lm"] = nxt[0]


def click_figure(img, marked, cal=None) -> go.Figure:
    h, w = img.shape[:2]
    shown = CT.draw_overlay(img, cal) if cal is not None else img
    fig = go.Figure(go.Image(source=jpeg_uri(shown), hoverinfo="skip"))
    xs, ys = np.meshgrid(np.arange(0, w, GRID_PX), np.arange(0, h, GRID_PX))
    fig.add_scatter(x=xs.ravel(), y=ys.ravel(), mode="markers", marker=dict(size=GRID_PX, opacity=0.01),
                    hovertemplate="x %{x}, y %{y}<extra></extra>", showlegend=False)
    if marked:
        names = list(marked)
        fig.add_scatter(x=[marked[n][0] for n in names], y=[marked[n][1] for n in names], mode="markers+text",
                        text=[str(i + 1) for i in range(len(names))], textposition="top right",
                        textfont=dict(color="#FFD400", size=13), marker=dict(color="#FF3B30", size=9, symbol="x"),
                        hovertext=names, hoverinfo="text", showlegend=False)
    fig.update_xaxes(visible=False, range=[0, w], constrain="domain")
    fig.update_yaxes(visible=False, range=[h, 0], scaleanchor="x", constrain="domain")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=int(min(640, 900 * h / w)), dragmode="select",
                      clickmode="event+select", newselection=dict(line=dict(color="#FFD400")))
    return fig


def calibration_step() -> None:
    if not ss("kind"):
        st.info("Choose a source first.")
        return
    dur = float(ss("duration") or 0)
    t = st.slider("Frame (s)", 0.0, max(dur, 0.1), min(1.0, dur), 0.5, key=K + "ft")
    img = frame_at(t)
    if img is None:
        st.warning("No frame available (the video file was not found).")
        return
    order = list(CT.landmarks()) + list(CT.NET_POINTS)
    st.session_state[K + "lm_order"] = order
    st.markdown("**Mark at least 4 court points spread over the court and at least one net-top point.** The four "
                "singles corners plus the two T points work well. The net top (centre strap or a post top) is needed "
                "for ball heights and speeds. Pick a point in the list, then drag a small box centred on it in the "
                "frame; the list moves on. Fine-tune in the table.")
    if K + "lm" not in st.session_state:
        st.session_state[K + "lm"] = order[0]
    st.selectbox("Point to mark next", order, key=K + "lm")
    marked = ss("points", {})
    st.plotly_chart(click_figure(img, marked, ss("cal")), key=K + "clickfig", on_select=_on_click,
                    selection_mode=("points", "box"), config={"displayModeBar": False, "scrollZoom": False},
                    width="stretch")
    tbl = pd.DataFrame([{"point": n, "x_px": v[0], "y_px": v[1]} for n, v in marked.items()],
                       columns=["point", "x_px", "y_px"])
    edited = st.data_editor(tbl, num_rows="dynamic", key=K + "pts_tbl", width="stretch",
                            column_config={"point": st.column_config.SelectboxColumn("Point", options=order, required=True)})
    b = st.columns(3)
    if b[0].button("Fit calibration", type="primary", key=K + "fit"):
        pts = {r["point"]: (float(r["x_px"]), float(r["y_px"])) for _, r in edited.dropna().iterrows()}
        fitted = None
        try:
            fitted = CT.fit(pts)
        except ValueError as exc:
            put("cal", None)
            st.error(str(exc))
        if fitted is not None:
            put("points", pts)
            put("cal", fitted)
            put("det", None)
            put("result", None)
            st.rerun()                     # redraw the frame with the projected court lines
    if b[1].button("Clear points", key=K + "clear"):
        put("points", {})
        put("cal", None)
        st.session_state.pop(K + "lm", None)
        st.rerun()
    cal = ss("cal")
    if cal is not None:
        from tennis_match.ball3d import camera_from_calibration
        _, note = camera_from_calibration(cal, tuple(ss("frame_size")))
        msg = (f"Calibration fitted from {len(cal.points)} court points; mean error {100 * cal.error_m:.0f} cm. "
               f"3D camera: {note}.")
        (st.success if cal.error_m < 0.3 and cal.net_points else st.warning)(msg)
        if not cal.net_points:
            st.info("Mark the net top (centre strap or a post top) so that ball heights and speeds can be measured.")
        st.caption("The yellow lines are the court lines projected from the calibration; they should sit on the real "
                   "lines.")
        b[2].download_button("Download calibration.json", CT.to_json(cal, ss("video") or "", ss("frame_size")),
                             "calibration.json", "application/json", key=K + "caldl")


# ---------- 3. processing ----------

@st.cache_resource(show_spinner="Loading the detector...")
def _model(weights: str | None):
    from computer_vision.model_loader import load_model
    return load_model(weights or None)


def process_step() -> None:
    cal = ss("cal")
    if cal is None:
        st.info("Fit the calibration first (step 2).")
        return
    if ss("kind") == "demo":
        st.caption("The demo uses a stand-in detector that misses the ball like a real one would (more often when it "
                   "is fast), adds false ball detections and a ball lying beside the court, and sees the umpire.")
        if st.button("Run detection", type="primary", key=K + "run"):
            from tennis_match.synthetic import SyntheticDetector
            m = demo_match()
            bar = st.progress(0.0, text="Starting")
            det = detect_frames(synthetic_frames(m, render=False), SyntheticDetector(m), cal, DetectConfig(),
                                m.n_frames, lambda f, msg: bar.progress(f, text=msg))
            put("det", det)
            put("result", None)
            bar.empty()
        if ss("det") is not None:
            st.success(f"Detections ready: {len(ss('det')):,}. Open the coach summary (step 4).")
        return
    if not ss("video"):
        st.info("The original video is not available; the saved analysis still works in steps 4-8.")
        return
    dur_min = float(ss("duration") or 0) / 60
    c = st.columns(3)
    rng = c[0].slider("Part of the video (min)", 0.0, max(dur_min, 0.1), (0.0, max(dur_min, 0.1)), 0.5, key=K + "rng")
    imgsz = c[1].select_slider("Image size (px)", [960, 1280, 1600], 1280, key=K + "imgsz")
    weights = c[2].text_input("Detector weights (optional)", key=K + "w", placeholder="yolo11n.pt or a tennis-ball model")
    ball_class = st.number_input("Ball class index in the weights", 0, 1000, 32, key=K + "bcls",
                                 help="32 is 'sports ball' in the standard COCO weights.")
    span = rng[1] - rng[0]
    st.caption("Every frame is analysed because the ball moves up to a metre between frames. On a laptop CPU this is "
               "slower than the video (roughly 3-8 frames per second at 1280 px); an NVIDIA GPU is much faster.")
    st.caption("Licence note: the default detector (Ultralytics YOLO) is AGPL-3.0; check its terms before commercial use.")
    if span <= IN_PAGE_MAX_MIN:
        if st.button("Run here", type="primary", key=K + "run"):
            try:
                model = _model(weights or None)
            except Exception as exc:
                st.error(f"The detector could not be loaded: {exc}")
                return
            cfg = DetectConfig(imgsz=int(imgsz), ball_class=int(ball_class), start_s=rng[0] * 60, end_s=rng[1] * 60)
            bar = st.progress(0.0, text="Starting")
            n = int(span * 60 * float(ss("fps") or 25))
            det = detect_frames(video_frames(ss("video"), cfg), model, cal, cfg, n,
                                lambda f, msg: bar.progress(f, text=msg))
            put("det", det)
            put("result", None)
            bar.empty()
            st.success(f"{len(det):,} detections.")
    else:
        st.info(f"{span:.0f} minutes is processed in the background; the run continues if this page is closed and "
                "resumes if stopped.")
    with st.expander("Process in the background (whole match, or add a set / 15-minute part)",
                     expanded=span > IN_PAGE_MAX_MIN):
        names = [p.name for p in jobs.list_folders()]
        target = st.selectbox("Match", ["A new match"] + names, key=K + "bg_t")
        name = (st.text_input("Match name", key=K + "bg_name", placeholder="Final 2026-12-14")
                if target == "A new match" else target)
        label = st.text_input("Label of this file", key=K + "bg_part", placeholder="Set 1")
        if st.button("Start in the background", key=K + "bg_go", disabled=not name):
            p = jobs.start_background(ss("video"), CT.to_json(cal, ss("video"), ss("frame_size")), name, int(imgsz),
                                      rng[0], rng[1], label or None, weights or None, int(ball_class))
            put("job", str(p))
        if ss("job"):
            job_monitor(ss("job"))


@st.fragment(run_every=3)
def job_monitor(folder: str) -> None:
    pr = jobs.read_progress(Path(folder))
    tot = max(pr.get("total_min", 0.0), 1e-6)
    st.progress(min(pr.get("done_min", 0.0) / tot, 1.0),
                text=f"{pr.get('status', '')}: {pr.get('done_min', 0):.1f} of {tot:.1f} min. {pr.get('message', '')}")
    c = st.columns(2)
    if jobs.is_running(Path(folder)) and c[0].button("Stop", key=K + "stop"):
        jobs.stop(Path(folder))
    if pr.get("status") == "done" and c[1].button("Open the match", key=K + "jobopen"):
        open_project(Path(folder))
        st.rerun()


# ---------- analysis ----------

def result():
    if ss("det") is None or ss("cal") is None:
        return None
    if ss("result") is None:
        with st.spinner("Finding the ball path, bounces, hits and points..."):
            r = AN.analyse(ss("det"), ss("cal"), tuple(ss("frame_size")), float(ss("fps") or 25), ss("names"),
                           ss("edits"))
        put("result", r)
    return ss("result")


def need_result():
    r = result()
    if r is None:
        st.info("Run detection first (step 3).")
    return r


def fmt(v, unit="", d=0):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else f"{v:.{d}f}{unit}"


def summary_step() -> None:
    r = need_result()
    if r is None:
        return
    st.markdown(f"<div class='fi-banner'>{AN.DISCLAIMER}</div>", unsafe_allow_html=True)
    with st.expander("Player names"):
        c = st.columns(2)
        a = c[0].text_input("Player nearest the camera in the first point", r.names.get("A", "Player A"), key=K + "nA")
        b = c[1].text_input("The other player", r.names.get("B", "Player B"), key=K + "nB")
        if st.button("Apply names", key=K + "names_go"):
            put("names", {"A": a, "B": b})
            put("result", None)
            if ss("project"):
                ed = ss("edits") if ss("edits") is not None else pd.DataFrame(columns=["point", "winner", "how"])
                jobs.save_edits(Path(ss("project")), ed, {"A": a, "B": b})
            st.rerun()
    q = r.quality
    st.caption(f"{len(r.points)} points, {len(r.shots)} shots ({fmt(q['inferred_shots_pct'])} % filled in from the rally "
               f"pattern). Ball seen in {fmt(q['ball_seen_pct'])} % of in-play frames. {q['close_calls']} close calls "
               "to check on video.")
    for name, row in r.stats.iterrows():
        st.markdown(f"**{name}**")
        c = st.columns(6)
        c[0].metric("Points won", f"{int(row['points won'])} of {int(row['points decided'])}")
        c[1].metric("1st serve in", fmt(row["1st serve in %"], " %"))
        c[2].metric("Double faults", int(row["double faults"]))
        c[3].metric("Errors (net/long/wide)", f"{int(row['errors'])} ({int(row['errors: net'])}/"
                                              f"{int(row['errors: long'])}/{int(row['errors: wide'])})")
        c[4].metric("Balls not returned", int(row["balls not returned by the opponent"]))
        c[5].metric("Distance per point", fmt(row["distance per point (m)"], " m"))
    if ss("kind") == "demo":
        demo_accuracy(r)
    st.subheader("What the coach should know")
    if not r.insights:
        st.info("No clear patterns yet: the rules need more points or shots before they say anything.")
    for i in r.insights:
        st.markdown(f"<div class='fi-card'><b>{i.player} - {i.area}: {i.title}</b><br>"
                    f"<b>What we saw:</b> {i.saw}<br><b>What it means:</b> {i.means}<br>"
                    f"<b>Try this:</b> {i.try_this}<br><span style='color:#8B949E'>Confidence: {i.confidence}</span></div>",
                    unsafe_allow_html=True)
    with st.expander("What the terms mean"):
        for k, v in GLOSSARY.items():
            st.markdown(f"**{k}**: {v}")
    c = st.columns(3)
    c[0].download_button("Points (CSV)", r.points.to_csv(index=False), "points.csv", "text/csv", key=K + "dl_p")
    c[1].download_button("Shots (CSV)", r.shots.to_csv(index=False), "shots.csv", "text/csv", key=K + "dl_s")
    c[2].download_button("Player numbers (CSV)", r.stats.to_csv(), "player_numbers.csv", "text/csv", key=K + "dl_st")


def demo_accuracy(r) -> None:
    m = demo_match()
    te = m.events
    tru = te[te["type"] == "bounce"]
    d = r.events[r.events["type"] == "bounce"]
    found = [((d["t"] - x).abs() <= 0.1).any() for x in tru["t"]]
    real = [((tru["t"] - x).abs() <= 0.1).any() for x in d["t"]]
    errs = []
    for x in tru.itertuples():
        j = (d["t"] - x.t).abs()
        if len(j) and j.min() <= 0.1:
            k = j.idxmin()
            errs.append(np.hypot(d.loc[k, "x"] - x.X, d.loc[k, "y"] - x.Y))
    tp = m.points.copy()
    tp["serve_t"] = [te[(te["point"] == q) & (te["type"] == "hit")]["t"].min() for q in tp["point"]]
    ok_w = 0
    for q in tp.itertuples():
        j = (r.points["t0"] - q.serve_t).abs()
        if len(j) and j.min() <= 2.5:
            ok_w += int(r.points.loc[j.idxmin(), "winner_side"] == ("near" if q.winner == "A" else "far"))
    st.markdown("**Demo accuracy (against the known truth)**")
    c = st.columns(4)
    c[0].metric("Bounces found", fmt(100 * np.mean(found) if found else np.nan, " %"))
    c[1].metric("Detected bounces that were real", fmt(100 * np.mean(real) if real else np.nan, " %"))
    c[2].metric("Bounce position error (median)", fmt(100 * np.median(errs) if errs else np.nan, " cm"))
    c[3].metric("Points with the right winner", f"{ok_w} of {len(tp)}")


def serve_step() -> None:
    r = need_result()
    if r is None:
        return
    cols = ["points served", "1st serve in %", "2nd serve in %", "double faults", "aces / unreturned serves",
            "1st serve points won %", "2nd serve points won %", "return points won %", "returns in %",
            "1st serve speed (km/h)", "serve T %", "serve body %", "serve wide %"]
    st.dataframe(r.stats[cols].T.round(1), width="stretch")
    st.caption("Serve speed is the average from the racket to the bounce; a radar gun shows a higher speed at the "
               "racket.")
    c = st.columns(2)
    for i, name in enumerate(r.stats.index):
        c[i % 2].plotly_chart(CH.landings(r.shots, name, "serve"), width="stretch", key=K + f"sv{i}")


def rally_step() -> None:
    r = need_result()
    if r is None:
        return
    cols = ["rally shots seen", "rally shots in %", "errors", "errors: net", "errors: long", "errors: wide",
            "balls not returned by the opponent", "deep %", "short %", "cross %", "line %", "middle %",
            "rally shot speed (km/h)", "contact behind baseline (m)", "shots from the net zone"]
    st.dataframe(r.stats[cols].T.round(1), width="stretch")
    c = st.columns(2)
    for i, name in enumerate(r.stats.index):
        c[i % 2].plotly_chart(CH.landings(r.shots, name, "rally"), width="stretch", key=K + f"rl{i}")
    c = st.columns(2)
    c[0].plotly_chart(CH.share_bars(r.stats, ["deep %", "short %"], "Depth of rally balls"), width="stretch",
                      key=K + "dep")
    c[1].plotly_chart(CH.share_bars(r.stats, ["cross %", "line %", "middle %"], "Direction of rally balls"),
                      width="stretch", key=K + "dir")
    from tennis_match.stats import rally_lengths
    rl = rally_lengths(r.points)
    if len(rl):
        st.plotly_chart(CH.rally_length_bars(rl), width="stretch", key=K + "rlen")
    if r.shots["speed_kmh"].notna().any():
        st.plotly_chart(CH.speed_box(r.shots), width="stretch", key=K + "spd")


def movement_step() -> None:
    r = need_result()
    if r is None:
        return
    cols = ["distance (m)", "distance per point (m)", "top speed (m/s, guide)", "time near the net %",
            "distance from the middle when the opponent hits (m)"]
    st.dataframe(r.stats[cols].T.round(1), width="stretch")
    st.caption("Distances come from the players' feet on the court during points (not between points). Top speed is "
               "smoothed and shown as a guide only.")
    c = st.columns(2)
    for i, name in enumerate(r.stats.index):
        c[i % 2].plotly_chart(CH.positions(r.tracks, r.shots, name, r.ids, r.names), width="stretch",
                              key=K + f"pos{i}")


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def points_step() -> None:
    r = need_result()
    if r is None:
        return
    st.caption("Correct any point the app got wrong (who won, how it ended); the numbers update when you save. "
               "'Unclear' points have no winner until corrected.")
    p = r.points.copy()
    view = p[["point", "t0", "server", "first_in", "double_fault", "shots", "winner", "how", "err", "confidence"]].copy()
    view["t0"] = view["t0"].map(mmss)
    names = list(r.names.values())
    ed = st.data_editor(view, key=K + "pts_ed", width="stretch", hide_index=True,
                        disabled=["point", "t0", "server", "first_in", "double_fault", "shots", "err", "confidence"],
                        column_config={"winner": st.column_config.SelectboxColumn("winner", options=[""] + names),
                                       "how": st.column_config.SelectboxColumn("how", options=[
                                           "ace or unreturned serve", "not returned", "error", "double fault",
                                           "unclear"])})
    c = st.columns(2)
    if c[0].button("Save corrections", key=K + "pts_save"):
        changed = ed[(ed["winner"] != view["winner"]) | (ed["how"] != view["how"])][["point", "winner", "how"]]
        old = ss("edits")
        edits = (pd.concat([old[~old["point"].isin(changed["point"])], changed]) if old is not None and len(old)
                 else changed)
        put("edits", edits)
        put("result", None)
        if ss("project"):
            jobs.save_edits(Path(ss("project")), edits, ss("names"))
        st.rerun()
    if c[1].button("Undo all corrections", key=K + "pts_reset"):
        put("edits", None)
        put("result", None)
        st.rerun()
    close = r.shots[r.shots["call"] == "close"]
    if len(close):
        st.markdown("**Close calls to check on video**")
        st.dataframe(close[["attempt", "player", "kind", "land_t", "land_x", "land_y"]].round(2), width="stretch",
                     hide_index=True)
    if not len(p):
        return
    st.markdown("**Clip of a point**")
    k = st.selectbox("Point", p["point"].tolist(), key=K + "clip_pt",
                     format_func=lambda q: f"Point {q} at {mmss(float(p.loc[p['point'] == q, 't0'].iloc[0]))}")
    if st.button("Make clip", key=K + "clip_go"):
        row = p[p["point"] == k].iloc[0]
        with st.spinner("Cutting the clip..."):
            path = clip(r, float(row["t0"]) - 1.0, float(row["t1"]) + 1.0)
        if path:
            st.video(path)
        else:
            st.warning("The clip could not be made (video not found or no encoder).")


def clip(r, t0: float, t1: float) -> str | None:
    import cv2
    from computer_vision.video_io import write_clip
    fps = float(ss("fps") or 25)
    pts = r.path.set_index("frame")
    bounces = r.events[r.events["type"] == "bounce"]
    cal = ss("cal")
    frames = []
    for f in range(max(int(t0 * fps), 0), int(t1 * fps)):
        img = frame_at(f / fps)
        if img is None:
            break
        img = img.copy()
        if f in pts.index:
            u, v = pts.loc[f, ["u", "v"]]
            cv2.circle(img, (int(u), int(v)), 9, (0, 220, 255), 2, cv2.LINE_AA)
        for b in bounces[(bounces["t"] <= f / fps) & (bounces["t"] >= f / fps - 1.5)].itertuples():
            uv = cal.H_inv @ np.array([b.x, b.y, 1.0])
            cv2.circle(img, (int(uv[0] / uv[2]), int(uv[1] / uv[2])), 7, (60, 60, 255), -1, cv2.LINE_AA)
        frames.append(img)
        if len(frames) > 60 * fps:
            break
    return write_clip(frames, fps, Path(tempfile.gettempdir()) / f"mv_clip_{int(t0 * 10)}.mp4")


def main() -> None:
    st.title("Match Video Lab")
    st.caption("Whole singles matches from one fixed camera behind a baseline: serves, rallies, shot placement, "
               "movement and plain-language coaching points.")
    tabs = st.tabs(["1. Source", "2. Calibrate court", "3. Detect", "4. Coach summary", "5. Serve and return",
                    "6. Rallies and shots", "7. Movement", "8. Points and clips"])
    steps = [source_step, calibration_step, process_step, summary_step, serve_step, rally_step, movement_step,
             points_step]
    for tab, fn in zip(tabs, steps):
        with tab:
            fn()
    state.provenance("video_derived", "algorithmic_estimate")


main()
