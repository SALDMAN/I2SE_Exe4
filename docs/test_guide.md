# Testing the real car

For the person who has the car. Do the steps in order and stop at the first one that fails. About 30 minutes.

**How to stop the car at any time:** press Stop on the phone page, press `q` in the picture window, or press Ctrl+C in the
terminal. If none of that works, pick the car up and switch it off. Always have a second person ready to pick it up.

On Mac or Linux write `.venv/bin/python` where this page says `python`. On Windows write `.venv\Scripts\python`.

## 1. Set up (needs internet)

```
git pull
python3 -m venv .venv            (Windows: py -m venv .venv)
.venv/bin/pip install -r requirements.txt
python -m pytest -q              takes about 3 minutes, must end with "passed"
python go.py                     the simulator window should drive laps by itself
```

## 2. Connect

Charge the car, switch it on, and join its Wi-Fi network (`FPV-...`). The internet will stop working; that is normal.

```
python run_car.py --time 20
```

Nothing is sent to the car yet. Put the car on the board by hand and move it slowly along the road.
**Good:** the yellow line stays on the dashed line, on straights and in bends.

**Measure the delay:** run `python run_car.py --time 60` again and point the car at a phone that shows a running stopwatch.
Take a photo with the phone's stopwatch and the computer window both visible. The difference between the two times is the delay.
Over 0.3 seconds: only drive slowly, and tell us.

## 3. Steering and motor, wheels in the air

Hold the car up so the wheels turn freely.

| Command | What must happen |
|---|---|
| `python -m fpv.car --go --wheel 80` | front wheels turn **right** |
| `python -m fpv.car --go --wheel 20` | front wheels turn **left** |
| `python -m fpv.car --go --wheel 50` | front wheels point **straight** |
| `python -m fpv.car --go --speed 20` | wheels roll forward, stop after 2 seconds |

If left and right are swapped, stop here and tell us.
If the wheels do not roll at 20, try 30, 40, 50, 60. **Write down the first speed that moves the car on the board.**

## 4. The car stops by itself

Put the car on the board and use the speed you wrote down for both numbers (here 30).

```
python run_car.py --go --max-speed 30 --min-speed 30 --time 20
```

- Cover the camera with your hand: the car must stop after about 1 second.
- Start again and let the time run out: it must stop after 20 seconds.

Do not go on if one of these fails.

## 5. One slow lap

```
python run_car.py --go --max-speed 30 --min-speed 30 --time 60
```

**Good:** one full lap with all wheels inside the two outer lines.
If it swings left and right on straights, add `--max-steer 35`.

## 6. Phone

```
python run_web.py --go --max-speed 30 --min-speed 30
```

Join the car's Wi-Fi with the phone and open the address that is printed. If the page does not open, allow Python in the
computer's firewall. Press Start, then Stop. Anyone on that Wi-Fi can press these buttons.

## 7. Faster

Raise `--max-speed` by 5 each time and keep `--min-speed` at the slow value. Three clean laps, then raise again.
Repeat steps 2 and 5 on every board you have: white #1, white #2 and the printed mat.

## Send back

1. The files named `car_...` from the `out` folder: two videos and a CSV for every run.
2. The first speed that moves the car, and the highest speed that gave three clean laps, for each board.
3. Which way the wheels turned in step 3.
4. The width of one lane and the height of the camera above the board, in cm.
5. The delay from step 2 (send the photo).
6. A phone video of any run that went wrong.

The videos show people in the room. Do not put them in the public GitHub repository.
