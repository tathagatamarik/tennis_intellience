# Match Video Lab: whole singles matches from one camera

The Match Video Lab (`dashboard/14_match_video_lab.py`, code in `tennis_match/`) analyses a whole match, or a match
built from several files (sets or 15-minute parts). The camera is fixed behind and above one baseline, for example
on a tripod or fence 4-8 m high. It is a prototype. All accuracy figures below come from a synthetic match, so treat
them as upper bounds. Real footage has not been tested yet.

## What it does

| Step | What happens |
|---|---|
| 1. Source | Synthetic demo, a video file on this computer (best for whole matches), an upload (up to 4 GB), or a saved match |
| 2. Calibrate court | Mark at least 4 court points and at least 1 net-top point. This gives the court-to-image mapping plus a full 3D camera, which is needed for ball heights and speeds |
| 3. Detect | Detects players and the ball in every frame. Up to 5 minutes runs on the page; anything longer runs in the background in 3-minute chunks that survive a restart. More files (sets, parts) can be added to the same match |
| 4. Coach summary | Key numbers per player, plain-language findings (what we saw / what it means / try this, with a confidence label), a glossary, and CSV downloads |
| 5. Serve and return | 1st / 2nd serve in %, double faults, unreturned serves, points won on 1st / 2nd serve and on return, serve speed, serve target (T / body / wide), serve landing map |
| 6. Rallies and shots | Rally shots in %, errors (net / long / wide), balls not returned, depth (deep / short), direction (cross / line / middle), ball speed, contact depth, net play, landing maps, points won by rally length |
| 7. Movement | Distance, distance per point, top speed (guide), time near the net, court-position heat map with contact points, recovery towards the middle |
| 8. Points and clips | List of every point; the coach can correct the winner and how the point ended (saved with the match). Close calls to check, and a clip of any point with the ball and bounces drawn on it |

## How it works

1. **Camera.** The court lines give a ground-plane homography. The net-top points then fix the camera height and
   focal length (solvePnP, seeded from the homography; focal length by search). On the synthetic match the
   reprojection error is about 1 px.
2. **Ball path.** Ball detections are linked frame to frame. Candidates that stay still are removed, which drops
   spare balls on the court and ball-like objects.
3. **Flights.** Each piece of path between direction changes is fitted with a gravity parabola in 3D (linear least
   squares, with a weak prior on the start height). Pieces that are physically implausible are dropped.
4. **Bounces and hits.**
   - A bounce is a kink in the image path that sits on the ground plane, or the end of a fitted flight.
   - A hit is the start of a flight that leaves the hitter's half, reverses direction, or follows a pause.
   - Shots that were not seen (ball hidden or blurred) are filled in from the rally pattern and marked *inferred*.
5. **Points.**
   - A gap of more than 2 s without the ball separates serve attempts.
   - The server is the player whose box the ball first appears near (the toss).
   - A second serve is a repeat serve by the same server from the same half within 20 s.
   - The point ends with the last ball: a bounce out, the ball stopping at the net, or a ball the opponent did not
     reach. Close calls (within 15 cm of a line) are not decided.
6. **Players.**
   - The near and far players are tracked on the court plane.
   - Each player's identity follows their shirt colour, so it survives change of ends.
   - Names come from the coach.

## Accuracy on the synthetic match

These figures come from 5-minute synthetic matches with 4 seeds, using a stand-in detector. It misses 15% of ball
detections, 40% when the ball is fast, and adds false detections, a loose ball and the umpire.

| Measure | Result |
|---|---|
| Bounces found | 60-74% |
| Detected bounces that were real | 92-98% |
| Bounce position error (median) | 17-25 cm |
| Hits found by the ball path alone | 47-66% (the rest are inferred) |
| Ball speed error | 3-7% |
| Points found | 100% (one or two extra split points per 5 minutes) |
| Right server | 94-100% |
| First serve in / out right | 59-100% |
| Rally length within 1 shot | 65-83% |
| Right point winner, all points | 47-89% |
| Right point winner, high-confidence points | 70-100% |
| Player position error (median) | near 0.03-0.07 m, far 0.17-0.21 m |

Read this as follows: bounce positions, serve placement, depth and direction are the most dependable outputs. The
automatic point winner is right on most high-confidence points but often wrong otherwise. Check it in step 8 before
using the score-based numbers (points won, serve points won).

## Processing a whole match

- Every frame is analysed because the ball travels up to a metre between frames.
- On a laptop CPU this is slower than real time, roughly 3-8 frames per second at 1280 px. A 2-hour match at 25 fps
  therefore takes several hours. An NVIDIA GPU is much faster.
- Use `tools/process_tennis_match.py` from a terminal, or the background option in step 3. Both save chunks under
  `tennis_matches/<match>/` (not tracked by git), and a stopped run continues where it stopped.
- Add each set or 15-minute file to the same match with its own label. The files must all have the same frame rate.

```
python tools/process_tennis_match.py --video D:/tennis/final.mp4 --calibration calibration.json --name "Final"
python tools/process_tennis_match.py --video D:/tennis/final_set2.mp4 --calibration cal2.json --name "Final" --part "Set 2"
```

The generic COCO detector (class 32, "sports ball") misses many tennis balls. A tennis-ball detector can be supplied
with `--weights` and `--ball-class`; the coach corrections in step 8 cover the rest. The default detector (Ultralytics
YOLO) is AGPL-3.0; check its terms before commercial use.

## Limits

- One fixed camera. Pans, zooms and a moving phone are not supported.
- Ball height and speed in the air are approximate:
  - air drag and spin are not modelled;
  - speed is the average from the racket to the bounce, which is lower than a radar gun at the racket.
- Line calls are estimates and are not a substitute for an umpire. Close calls are listed for checking on video.
- The score (games, sets) is not tracked yet; points are listed in order.
- Stroke type (forehand / backhand) is not classified from the match video. Use the Video Biomechanics Lab for
  technique on single strokes.
- Doubles is not supported.
- Players should know that they are being filmed and agree to it (consent).
