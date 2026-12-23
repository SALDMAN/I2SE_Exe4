# Ex4 — The Amazing Race: autonomous FPV control of a mini RC car

## Problem
Given the FPV video of a mini RC car, compute — in real time — the middle of the lane and
the required controls (**Wheel** 0–100 %, 50 % = straight; **Speed** 0–100 %, no reverse), so the car
can drive as many laps as possible in 1 minute without leaving the lane and **without a human in the loop**.

## Scope
**Phase 1 (this repo, the gate to receive the car)**
- (a) Lane-center detection on real FPV videos + overlay of yellow center line, `Wheel`, `Speed`.
- (b) A pure-Python FPV simulator that looks like the real videos, driven by the *same* detector + controller.
- Recordings for every run: original video, overlay video, CSV `time,frame,wheel,speed` at the original FPS.
- Docs: this README, [SRS.md](SRS.md), [docs/simulation_review.md](docs/simulation_review.md),
  [docs/discovery.md](docs/discovery.md), [docs/sim_vs_real.md](docs/sim_vs_real.md).

**Phase 2 (not done yet)**: connect the real car (`my-car-control`), the smartphone web app, race tuning.
The code is split so these plug in without touching the vision/control core (see *Architecture*).

## Quick start (Windows, Python 3.10+)
```
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_video.py            # overlay on all videos in Ex4_FPV/  -> out/
.venv\Scripts\python run_sim.py              # autonomous lap in the simulator (live window, q = quit)
.venv\Scripts\python run_sim.py --headless   # same, no window
.venv\Scripts\python -m pytest -q            # tests
```
Put the FPV videos in `Ex4_FPV/` (files named `4.mp4` … `8.mp4` are processed by default).
Outputs go to `out/`: `<name>_original.mp4`, `<name>_overlay.mp4`, `<name>.csv`.

## Architecture
```
frame (video / simulator / later live camera)
   -> LaneDetector (fpv/detector.py)   lane-center points + error
   -> Controller   (fpv/controller.py) Wheel %, Speed %
   -> Recorder     (fpv/recorder.py)   original + overlay video + CSV
   -> car          Sim (fpv/sim.py) now;  my-car-control API in Phase 2
```
- **Detector**: classical OpenCV. Dark-line mask, then scan rows in the lower image, find the nearest line on
  each side of the car, take the midpoint, use the expected (perspective) lane width when a dashed line is
  missing, robust-fit a smooth center line. No training data needed.
- **Controller**: PD on lateral error + lane heading; slows down in sharp turns.
- **Simulator**: ground-plane perspective rendering (camera height, FOV, horizon matched to the videos),
  white board with black solid edges + dashed middle line, kinematic bicycle car with steering/motor lag.

## Known limitations (honest status)
- Real-video overlays are heuristic; frames with ambiguous lines (wide open board, camera roll, board edge) can be wrong.
  There is no ground truth for the real videos, so quality is judged visually (see `docs/sim_vs_real.md`).
- `my-car-control` was not available when this was built, so the car API is not integrated yet (Phase 2).
- The simulator track is our own design, not a copy of the course track.
