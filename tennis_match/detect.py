"""Run a detector over video frames: people (to find the two players) and ball candidates.

The ball is small and fast, so every frame is analysed (25-30 per second) at a large image size (1280 px). On a
laptop CPU this runs slower than real time; long matches are processed in the background in chunks (jobs.py).
Generic COCO weights find a tennis ball only part of the time; a tennis-ball model can be set by path and class.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from tennis_match.court import CourtCal

DET_COLS = ["frame", "t", "cls", "conf", "x1", "y1", "x2", "y2", "u", "v", "x", "y", "hist"]


@dataclass
class DetectConfig:
    person_class: int = 0
    ball_class: int = 32
    person_conf: float = 0.35
    ball_conf: float = 0.08
    imgsz: int = 1280
    stride: int = 1                 # analyse every frame (the ball needs it)
    start_s: float = 0.0
    end_s: float | None = None


def _arr(x) -> np.ndarray:
    x = x.cpu().numpy() if hasattr(x, "cpu") else x
    return np.asarray(x)


def shirt_hist(frame: np.ndarray, x1, y1, x2, y2, bins=(8, 4)) -> np.ndarray:
    """Hue-saturation histogram of the upper body (15-50 % of the box height), normalised."""
    import cv2
    h, w = y2 - y1, x2 - x1
    ya, yb, xa, xb = int(y1 + 0.15 * h), int(y1 + 0.5 * h), int(x1 + 0.2 * w), int(x2 - 0.2 * w)
    H, W = frame.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb - ya < 2 or xb - xa < 2:
        return np.full(bins[0] * bins[1] + 1, np.nan)
    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256]).ravel()
    bright = float((hsv[..., 2] > 170).mean())                 # white / light kit
    v = np.r_[hist / max(hist.sum(), 1), bright]
    return v


def detect_frames(frames: Iterable[tuple[int, float, np.ndarray]], model, cal: CourtCal, cfg: DetectConfig,
                  n_expected: int = 1, progress: Callable[[float, str], None] | None = None) -> pd.DataFrame:
    """frames: (frame index, time s, BGR frame). People keep feet on the court area; ball candidates are kept anywhere."""
    rows = []
    for k, (idx, t, frame) in enumerate(frames):
        if hasattr(model, "set_index"):
            model.set_index(idx)
        res = model.predict(frame, conf=min(cfg.person_conf, cfg.ball_conf), classes=[cfg.person_class, cfg.ball_class],
                            imgsz=cfg.imgsz, verbose=False)
        b = getattr(res[0], "boxes", None) if res else None
        if b is not None and len(_arr(b.xyxy)):
            xyxy = _arr(b.xyxy).reshape(-1, 4).astype(float)
            cls = _arr(b.cls).astype(int).ravel()
            conf = _arr(b.conf).astype(float).ravel()
            for (x1, y1, x2, y2), c, cf in zip(xyxy, cls, conf):
                if c == cfg.person_class and cf >= cfg.person_conf:
                    u, v = (x1 + x2) / 2, y2
                    x, y = cal.to_court([[u, v]])[0]
                    if not cal.in_area([[x, y]])[0]:
                        continue
                    rows.append((idx, t, 0, cf, x1, y1, x2, y2, u, v, x, y, shirt_hist(frame, x1, y1, x2, y2)))
                elif c == cfg.ball_class and cf >= cfg.ball_conf:
                    rows.append((idx, t, 32, cf, x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2, np.nan, np.nan, None))
        if progress and k % 25 == 0:
            progress(min(1.0, (k + 1) / max(n_expected, 1)), f"Detecting players and ball: {t / 60:.1f} min of video")
    if progress:
        progress(1.0, "Detection finished")
    return pd.DataFrame(rows, columns=DET_COLS)


def video_frames(path: str, cfg: DetectConfig):
    from computer_vision.video_io import iter_frames
    for idx, t, frame in iter_frames(path, cfg.start_s, cfg.end_s, stride=cfg.stride, long_side=None, max_frames=10 ** 9):
        yield idx, t, frame


def synthetic_frames(m, start_s: float = 0.0, end_s: float | None = None, render: bool = True):
    """Frames of the synthetic match; render=False yields a tiny placeholder (the stand-in detector ignores pixels)
    with player colours still drawn where the boxes are, so the colour step works."""
    a = int(start_s * m.fps)
    b = m.n_frames if end_s is None else min(m.n_frames, int(end_s * m.fps))
    for i in range(a, b):
        yield i, i / m.fps, (m.frame(i) if render else _colour_patch(m, i))


def _colour_patch(m, i):
    from tennis_match.synthetic import SHIRTS, player_box
    img = np.zeros((m.cam.h, m.cam.w, 3), np.uint8)
    for pid, (x, y) in zip(("A", "B"), m._P[i]):
        x1, y1, x2, y2 = player_box(m.cam, x, y).astype(int)
        img[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = SHIRTS[pid]
    return img
