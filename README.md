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

**Not done yet:** a confirmed lap by the real car. It is very slow at the default motor power (`--power 16`) and turns too
wide for sharp bends at the default steering (`--steer-power 64`); both can be raised. In the second test it passed the first sharp
bend and left the road in the hairpin after it. That is fixed in the simulator and not yet tried on the car.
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
| `python go.py pink pink` | another board: `board1`, `board2`, `pink`, `yair` (hand-drawn, sharp bends), `oval`; colours: `white`, `pink`, `dark` |
| `python run_video.py` | overlay on all videos in `Ex4_FPV/` (put the course videos there) |
| `python run_car.py` | camera of the real car, sends nothing; add `--go` to drive |
| `python run_web.py` | the same with a page for the phone; add `--go` to drive |
| `python sweep.py 70 45` | tries a speed on every board with a late picture |
| `python score_video.py --video FILE` | how steadily the road is found in a video |
| `python -m pytest -q` | all tests, about 4 minutes |

Results go to `out/`: `<name>_original.mp4`, `<name>_overlay.mp4`, `<name>.csv`.

## Architecture
```
frame (video / simulator / live camera)
   -> LaneDetector (fpv/detector.py)   line to follow + how sure we are
   -> Motion       (fpv/motion.py)     moves that line to where the car is now (the picture is late)
   -> Controller   (fpv/controller.py) Wheel %, Speed %
   -> Recorder     (fpv/recorder.py)   original + overlay video + CSV
   -> car          Sim (fpv/sim.py)  or  RealCar (fpv/car.py)
DriveLoop (fpv/live.py) runs this for the real car and decides when to stop.
```
- **Detector**: classical OpenCV, no training. Looks at the ground from above and searches for the arc with a dashed
  line in the middle and a solid line on both sides. Works for dark lines on a light board and light lines on a dark mat.
- **Controller**: steers at a point of the line 18 cm ahead; slows down in bends.
- **Late picture**: the video arrives about 0.3 s late. We know which commands were sent since then, so we work out how far
  the car has moved and steer from there. If the detector loses the road in a sharp bend or jumps to another one, the car
  slowly follows the road it remembers for a short distance (12 cm, at most 3 s). Set `--delay`, `--top-speed` and `--turn-circle` to
  what you measured.
- **Next road**: a road behind a solid line is not ours, even when it is easier to see than our own in a sharp bend. If only
  the outer line of our road is still in view, the car follows that one.
- **Phone page**: the car accepts only one Wi-Fi device, the computer. The phone connects to the computer by USB or hotspot.
- **Driving line**: the dashed line by default, because it leaves the most room on both sides. `--target left|right`
  drives in one lane.
- **Automatic stops**: no new picture for 0.5 s, road not seen for 1 s, time is up, or the program ends.
- **Simulator**: the course boards traced from photos, seen through a camera like the real one.

## Known limitations
- The front wheels must turn far enough. In the simulator 20 degrees is too little for every board, 24 is enough for white
  board #1 and Yair's board, and pink needs about 30. In the first test the real car turned about 18 (`--steer-power 64`).
- Speeds, steering strength and delay in the simulator are guesses until they are measured on the real car.
- **Late picture:** tested in the simulator only, at a steady 0.3 s. Speed 70/45 is the safe choice there; 80/50 leaves the
  road once in 15 runs when the car is 20 % faster than expected. Measure the delay and the top speed (test guide, steps 2 and 3) before driving fast.
- The road can be "found" for a moment when the car is already off the board, so the 1-second stop is not guaranteed there.
- There is no car video of the pink board or white board #2; those were tested only in the simulator (and pink on
  recoloured frames).
- The mat is tested on videos only. The simulator's `dark` colours use board 1's shape without the mat's drawings.
- Detection results and known misses: [docs/sim_vs_real.md](docs/sim_vs_real.md).
