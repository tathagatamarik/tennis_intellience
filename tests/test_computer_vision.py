"""CV module: imports cleanly without ultralytics, mocked detector pipeline, IoU tracker, homography round-trip."""
from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


# ---------------------------------------------------------------- import-absent
def test_cv_imports_without_ultralytics(monkeypatch):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise ImportError("No module named 'ultralytics' (mocked)")
        return real(name, *a, **k)

    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setattr(importlib, "import_module", fake)
    for m in [m for m in list(sys.modules) if m.startswith("computer_vision")]:
        monkeypatch.delitem(sys.modules, m)
    ml = importlib.import_module("computer_vision.model_loader")
    importlib.import_module("computer_vision.pipeline")
    importlib.import_module("computer_vision.court_mapping")
    st = ml.backend_status()
    assert st.ultralytics is False and "not importable" in st.message
    with pytest.raises(ml.CVUnavailable):
        ml.load_model()


# ---------------------------------------------------------------- mocked pipeline
def _synthetic_video(path, n=24, w=320, h=180):
    """Near player (low in frame), far player (high in frame), and a brief third person (ball kid) in 6 frames."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    boxes = []
    for i in range(n):
        f = np.full((h, w, 3), (90, 70, 30), np.uint8)
        fb = [[100 + 3 * i, 110, 124 + 3 * i, 170], [180 - 2 * i, 20, 194 - 2 * i, 52]]
        if 6 <= i < 12:
            fb.append([290, 120, 305, 150])
        for x0, y0, x1, y1 in fb:
            cv2.rectangle(f, (x0, y0), (x1, y1), (230, 230, 230), -1)
        vw.write(f)
        boxes.append(fb)
    vw.release()
    return boxes


class _Boxes:
    def __init__(self, xyxy, cls, conf, ids=None):
        self.xyxy, self.cls, self.conf, self.id = np.asarray(xyxy, float), np.asarray(cls), np.asarray(conf), ids


class MockModel:
    """Returns the ground-truth rectangles of the synthetic video as detections (scaled to the processed frame)."""

    def __init__(self, boxes, with_ids: bool):
        self.boxes, self.with_ids, self.calls = boxes, with_ids, 0

    def _res(self, frame):
        i = min(self.calls, len(self.boxes) - 1)
        self.calls += 1
        b = np.asarray(self.boxes[i], float)
        ids = np.arange(1, len(b) + 1) if self.with_ids else None
        return [SimpleNamespace(boxes=_Boxes(b, [0] * len(b), [0.9] * len(b), ids))]

    def predict(self, frame, **kw):
        return self._res(frame)

    def track(self, frame, **kw):
        if not self.with_ids:
            raise RuntimeError("tracker unavailable")
        return self._res(frame)


@pytest.mark.parametrize("with_ids", [True, False])
def test_mocked_pipeline(tmp_path, with_ids):
    from computer_vision.pipeline import CVConfig, process_video, tracks_with_roles
    path = tmp_path / "clip.avi"
    boxes = _synthetic_video(path)
    model = MockModel(boxes, with_ids)
    res = process_video(str(path), model, CVConfig(stride=1, long_side=320, max_frames=50, gallery_size=4))
    d = res.detections
    assert res.n_frames == 24 and len(d) == 24 * 2 + 6
    assert (d["provenance"] == "video_derived").all()
    assert d["track_id"].nunique() == 3, d["track_id"].unique()
    assert res.tracker == ("bytetrack" if with_ids else "iou_fallback")
    roles = res.roles.set_index("track_id")["label"]
    first = d[d["frame"] == d["frame"].min()].sort_values("y2")["track_id"].tolist()
    assert roles[first[-1]] == "Near player" and roles[first[0]] == "Far player"
    assert (roles == "Other").sum() == 1
    assert len(res.gallery) == 4 and res.gallery[0].shape == (180, 320, 3)
    assert len(tracks_with_roles(res)) == 54



def test_iou_tracker_keeps_ids():
    from computer_vision.player_tracking import IoUTracker
    tr = IoUTracker()
    a = tr.update(np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float))
    b = tr.update(np.array([[52, 51, 62, 61], [1, 0, 11, 10]], float))
    assert list(b) == [a[1], a[0]]


# ---------------------------------------------------------------- homography
def test_homography_round_trip():
    import pandas as pd
    from computer_vision.court_mapping import TEMPLATES, add_court_coords, apply_homography, compute_homography, track_kinematics
    from computer_vision.player_roles import assign_roles, roles_from_court
    H_true = np.array([[0.02, 0.004, -3.0], [0.0005, 0.06, -2.0], [0.00002, 0.0021, 1.0]])
    court = np.array([[x, y] for _, x, y in TEMPLATES["Service boxes (both T points + service-line ends)"]], float)
    px = apply_homography(np.linalg.inv(H_true), court)
    H, err = compute_homography(px[:4], court[:4])
    assert err < 1e-6
    assert np.allclose(apply_homography(H, px), court, atol=1e-5)
    with pytest.raises(ValueError):
        compute_homography(px[:3], court[:3])
    # a player moving 4 m along the baseline at 2 m/s
    t = np.arange(0, 2.01, 0.1)
    pts = np.column_stack([3 + 2 * t, np.full(t.size, -0.5)])
    p = apply_homography(np.linalg.inv(H), pts)
    df = pd.DataFrame({"track_id": 1, "t": t, "x1": p[:, 0] - 5, "x2": p[:, 0] + 5, "y1": p[:, 1] - 30, "y2": p[:, 1]})
    out = add_court_coords(df, H)
    k = track_kinematics(out)
    assert np.isclose(k.loc[0, "distance_m"], 4, rtol=0.02) and np.isclose(k.loc[0, "mean_speed_ms"], 2, rtol=0.02)
    # roles from court y: the track at y = -0.5 is the near player whatever its pixel position
    det = df.assign(frame=range(len(df)), cls=0)
    roles = assign_roles(det)
    assert roles_from_court(out, roles).iloc[0]["label"] == "Near player"


def test_templates_have_at_least_four_points():
    from computer_vision.court_mapping import TEMPLATES
    assert all(len(v) >= 4 for v in TEMPLATES.values())
