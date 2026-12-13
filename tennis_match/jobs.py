"""Match projects and long-video processing (chunked, resumable, in the background).

A project (tennis_matches/<name>/) holds the calibration, the detections of every part (whole match, or sets /
15-minute files added one after another), coach names and point corrections. Each part is processed in chunks of a
few minutes; finished chunks are kept, so a stopped run continues where it stopped.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from config.settings import ROOT
from tennis_match import court
from tennis_match.detect import DetectConfig, detect_frames, video_frames

DEFAULT_ROOT = ROOT / "tennis_matches"
CLI = ROOT / "tools" / "process_tennis_match.py"


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:60] or "match"


def _write_progress(p: Path, **kw) -> None:
    cur = read_progress(p)
    cur.update(kw, updated=time.time())
    tmp = p / "progress.json.tmp"
    tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
    os.replace(tmp, p / "progress.json")


def read_progress(project: Path) -> dict:
    f = Path(project) / "progress.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def list_projects(root: Path = DEFAULT_ROOT) -> list[Path]:
    return sorted([p for p in Path(root).glob("*") if (p / "detections.pkl").exists()]) if Path(root).exists() else []


def list_folders(root: Path = DEFAULT_ROOT) -> list[Path]:
    return sorted([p for p in Path(root).glob("*") if p.is_dir()]) if Path(root).exists() else []


def save_project(root: Path, name: str, cal: court.CourtCal, det: pd.DataFrame, meta: dict) -> Path:
    p = Path(root) / slug(name)
    p.mkdir(parents=True, exist_ok=True)
    det.to_pickle(p / "detections.pkl")
    (p / "calibration.json").write_text(court.to_json(cal, meta.get("video", ""), meta.get("frame_size")), encoding="utf-8")
    (p / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return p


def load_project(p: Path) -> dict:
    p = Path(p)
    cal, _ = court.from_json((p / "calibration.json").read_text(encoding="utf-8"))
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    edits = pd.read_csv(p / "point_edits.csv") if (p / "point_edits.csv").exists() else None
    return {"path": p, "cal": cal, "det": pd.read_pickle(p / "detections.pkl"), "meta": meta, "edits": edits}


def save_edits(p: Path, edits: pd.DataFrame, names: dict | None = None) -> None:
    edits.to_csv(Path(p) / "point_edits.csv", index=False)
    if names:
        f = Path(p) / "meta.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["names"] = names
        f.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def process_video(video: str, cal: court.CourtCal, name: str, model, cfg: DetectConfig, root: Path = DEFAULT_ROOT,
                  part_label: str | None = None, chunk_min: float = 3.0,
                  progress: Callable[[float, str], None] | None = None) -> Path:
    """Detect players and ball over [cfg.start_s, cfg.end_s] of the video in chunks; add it to project `name` as a part
    placed after the previous parts. Frame numbers are made continuous across parts."""
    from computer_vision.video_io import video_info
    info = video_info(video)
    end = cfg.end_s if cfg.end_s is not None else info.duration_s
    p = Path(root) / slug(name)
    p.mkdir(parents=True, exist_ok=True)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {"name": name}
    parts = meta.get("parts", [])
    label = part_label or f"Part {len(parts) + 1}"
    others = [q for q in parts if q["label"] != label]
    if others and abs(others[0].get("fps", info.fps) - info.fps) > 0.5:
        raise ValueError("All parts of a match must have the same frame rate.")
    offset_s = sum(q["end_s"] - q["start_s"] for q in others) + 5.0 * len(others)
    chunks = p / "chunks"
    chunks.mkdir(exist_ok=True)
    key = slug(label)
    step = chunk_min * 60
    bounds, s = [], cfg.start_s
    while s < end - 1e-6:
        bounds.append((s, min(end, s + step)))
        s += step
    t0 = time.time()
    _write_progress(p, status="running", part=label, total_min=(end - cfg.start_s) / 60, done_min=0.0, pid=os.getpid(),
                    started=t0, message="Starting")
    try:
        for k, (a, b) in enumerate(bounds):
            f = chunks / f"{key}_{k:03d}.pkl"
            if f.exists():
                continue
            c = DetectConfig(**{**cfg.__dict__, "start_s": a, "end_s": b})

            def prog(frac, msg, a=a, b=b):
                done = (a - cfg.start_s + frac * (b - a)) / 60
                total = (end - cfg.start_s) / 60
                el = time.time() - t0
                eta = el / done * (total - done) if done > 0.05 else None
                _write_progress(p, done_min=done, eta_s=eta, elapsed_s=el, message=msg)
                if progress:
                    progress(min(done / total, 1.0), msg)
            n = int((b - a) * info.fps / max(c.stride, 1))
            detect_frames(video_frames(video, c), model, cal, c, n, prog).to_pickle(f)
        det = pd.concat([pd.read_pickle(chunks / f"{key}_{k:03d}.pkl") for k in range(len(bounds))], ignore_index=True)
        det = det.assign(t=det["t"] - cfg.start_s + offset_s, part=label)
        det["frame"] = (det["t"] * info.fps).round().astype(int)
        if (p / "detections.pkl").exists():
            old = pd.read_pickle(p / "detections.pkl")
            det = pd.concat([old[old["part"] != label], det], ignore_index=True).sort_values(["t"]).reset_index(drop=True)
        meta["parts"] = others + [{"label": label, "video": str(Path(video).resolve()), "offset_s": offset_s,
                                   "start_s": float(cfg.start_s), "end_s": float(end), "fps": info.fps}]
        meta.update(name=name, fps=info.fps, frame_size=[info.width, info.height], video=meta.get("video") or str(video))
        save_project(Path(root), name, cal, det, meta)
        _write_progress(p, status="done", done_min=(end - cfg.start_s) / 60, elapsed_s=time.time() - t0,
                        message=f"Finished {label}: {len(det):,} detections in the project")
    except Exception as exc:                          # reported to the app; finished chunks are kept
        _write_progress(p, status="error", message=f"{type(exc).__name__}: {exc}")
        raise
    return p


def start_background(video: str, calibration_json: str, name: str, imgsz: int, start_min: float, end_min: float | None,
                     part_label: str | None = None, weights: str | None = None, ball_class: int = 32,
                     root: Path = DEFAULT_ROOT) -> Path:
    p = Path(root) / slug(name)
    p.mkdir(parents=True, exist_ok=True)
    cal_file = p / "calibration_pending.json"
    cal_file.write_text(calibration_json, encoding="utf-8")
    args = [sys.executable, str(CLI), "--video", video, "--calibration", str(cal_file), "--name", name,
            "--imgsz", str(imgsz), "--start", str(start_min), "--root", str(root), "--ball-class", str(ball_class)]
    if end_min is not None:
        args += ["--end", str(end_min)]
    if part_label:
        args += ["--part", part_label]
    if weights:
        args += ["--weights", weights]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    log = open(p / "process.log", "a", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    _write_progress(p, status="starting", pid=proc.pid, part=part_label or "", message="Loading the detector",
                    started=time.time(), done_min=0.0)
    return p


def is_running(project: Path) -> bool:
    pr = read_progress(project)
    pid = pr.get("pid")
    if not pid or pr.get("status") not in ("starting", "running"):
        return False
    try:
        import psutil
        return psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return time.time() - pr.get("updated", 0) < 120


def stop(project: Path) -> bool:
    pr = read_progress(project)
    pid = pr.get("pid")
    if not pid:
        return False
    try:
        import psutil
        psutil.Process(int(pid)).terminate()
    except Exception:
        return False
    _write_progress(Path(project), status="stopped", message="Stopped; start again to continue")
    return True
