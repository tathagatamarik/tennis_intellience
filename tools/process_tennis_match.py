"""Process a long tennis video (a whole match, a set or a 15-minute part) in the background.

    python tools/process_tennis_match.py --video D:/matches/final.mp4 --calibration calibration.json --name "Final"
    python tools/process_tennis_match.py --video D:/matches/final_set2.mp4 --calibration cal2.json --name "Final" --part "Set 2"

Download calibration.json from the Match Video Lab (court calibration step) after marking the court on a frame of
the same video. Every frame is analysed (the ball needs it); on a CPU this takes longer than the video itself, so an
NVIDIA GPU is recommended for whole matches. Finished chunks are saved, so a stopped run resumes. Open the result in
the Match Video Lab under "Saved match".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from computer_vision.model_loader import load_model  # noqa: E402
from tennis_match import court, jobs  # noqa: E402
from tennis_match.detect import DetectConfig  # noqa: E402


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--video", required=True)
    a.add_argument("--calibration", required=True, help="calibration.json from the app")
    a.add_argument("--name", required=True, help="match name (the project folder)")
    a.add_argument("--part", default=None, help='label of this file, e.g. "Set 2"; added after earlier parts')
    a.add_argument("--start", type=float, default=0.0, help="start minute in this file")
    a.add_argument("--end", type=float, default=None, help="end minute in this file (default: the end)")
    a.add_argument("--imgsz", type=int, default=1280)
    a.add_argument("--weights", default=None, help="detector weights (default: the app's YOLO weights)")
    a.add_argument("--ball-class", type=int, default=32, help="class index of the ball in the weights")
    a.add_argument("--chunk", type=float, default=3.0, help="minutes per saved chunk")
    a.add_argument("--root", default=str(jobs.DEFAULT_ROOT))
    args = a.parse_args()
    cal, _ = court.from_json(Path(args.calibration).read_text(encoding="utf-8"))
    model = load_model(args.weights)
    cfg = DetectConfig(imgsz=args.imgsz, ball_class=args.ball_class, start_s=args.start * 60,
                       end_s=None if args.end is None else args.end * 60)
    p = jobs.process_video(args.video, cal, args.name, model, cfg, Path(args.root), args.part, args.chunk,
                           progress=lambda f, m: print(f"{100 * f:5.1f} %  {m}", flush=True))
    print(f"Saved to {p}")


if __name__ == "__main__":
    main()
