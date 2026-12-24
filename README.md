# Ex4 — The Amazing Race: autonomous FPV control of a mini RC car

## Problem
Given the FPV video of a mini RC car, compute — in real time — the middle of the lane and
the required controls (**Wheel** 0–100 %, 50 % = straight; **Speed** 0–100 %, no reverse), so the car
can drive as many laps as possible in 1 minute without leaving the lane and **without a human in the loop**.

## Scope
- Finds the road on real FPV videos and draws the line to follow (yellow), `Wheel` and `Speed`.
- A pure-Python FPV simulator with the course boards, driven by the *same* detector and controller.
- Drives the real car over Wi-Fi, with automatic stops, and a phone page with Start / Stop / speed limit.
- Every run is recorded: original video, overlay video, CSV `time,frame,wheel,speed`.

**Not done yet:** driving the real car. The software has only been tested on recorded videos and in the simulator.
Follow [docs/test_guide.md](docs/test_guide.md) for the first drives.

Docs: [SRS.md](SRS.md), [docs/simulation_review.md](docs/simulation_review.md),
[docs/discovery.md](docs/discovery.md), [docs/sim_vs_real.md](docs/sim_vs_real.md).

## Quick start (Python 3.10+)
Windows:
```
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python go.py
```
Mac / Linux:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python go.py
```
A window opens and the car races for 60 seconds in the simulator (`q` = quit). Other commands:

| Command | What it does |
|---|---|
| `python go.py pink pink` | another board: `board1`, `board2`, `pink`, `oval`; colours: `white`, `pink`, `dark` |
| `python run_video.py` | overlay on all videos in `Ex4_FPV/` (put the course videos there) |
| `python run_car.py` | camera of the real car, sends nothing; add `--go` to drive |
| `python run_web.py` | the same with a page for the phone; add `--go` to drive |
| `python sweep.py` | tries controller settings on every board |
| `python score_video.py --video FILE` | how steadily the road is found in a video |
| `python -m pytest -q` | all tests, about 3 minutes |

Results go to `out/`: `<name>_original.mp4`, `<name>_overlay.mp4`, `<name>.csv`.

## Architecture
```
frame (video / simulator / live camera)
   -> LaneDetector (fpv/detector.py)   line to follow + how sure we are
   -> Controller   (fpv/controller.py) Wheel %, Speed %
   -> Recorder     (fpv/recorder.py)   original + overlay video + CSV
   -> car          Sim (fpv/sim.py)  or  RealCar (fpv/car.py)
DriveLoop (fpv/live.py) runs this for the real car and decides when to stop.
```
- **Detector**: classical OpenCV, no training. Looks at the ground from above and searches for the arc with a dashed
  line in the middle and a solid line on both sides. Works for dark lines on a light board and light lines on a dark mat.
- **Controller**: steers at a point of the line 18 cm ahead; slows down in bends.
- **Driving line**: the dashed line by default, because it leaves the most room on both sides. `--target left|right`
  drives in one lane.
- **Automatic stops**: no new picture for 0.5 s, road not seen for 1 s, time is up, or the program ends.
- **Simulator**: the course boards traced from photos, seen through a camera like the real one.

## Known limitations
- The real car has not driven with this code yet. Speeds, steering strength and delay in the simulator are guesses.
- **Video delay is not handled yet.** The simulator has no delay; the real picture arrives late over Wi-Fi. Tried in the
  simulator: with 0.2 s delay the car laps at speed 60/40 but leaves the road at 100/60; with 0.3 s only about 35/25
  works; with 0.5 s even that fails on white board #1. Measure the delay (test guide, step 2) before driving fast.
- The road can be "found" for a moment when the car is already off the board, so the 1-second stop is not guaranteed there.
- There is no car video of the pink board or white board #2; those were tested only in the simulator (and pink on
  recoloured frames).
- The mat is tested on videos only. The simulator's `dark` colours use board 1's shape without the mat's drawings.
- Detection results and known misses: [docs/sim_vs_real.md](docs/sim_vs_real.md).
