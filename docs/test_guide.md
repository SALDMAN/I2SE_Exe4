# Testing the real car

For the person who has the car. Do the steps in order and stop at the first one that fails. About 30 minutes.

**How to stop the car at any time:** press Stop on the phone page, press `q` in the picture window, or press Ctrl+C in the
terminal. If none of that works, pick the car up and switch it off. Always have a second person ready to pick it up.

On Mac or Linux write `.venv/bin/python` where this page says `python`. On Windows write `.venv\Scripts\python`.

## 1. Set up (needs internet)

```
git clone -b sharp-bends https://github.com/SALDMAN/I2SE_Exe4.git
cd I2SE_Exe4
python3 -m venv .venv            (Windows: py -m venv .venv)
.venv/bin/pip install -r requirements.txt
python -m pytest -q              takes about 4 minutes, must end with "passed"
python go.py                     the simulator window should drive laps by itself
```

If you already have this folder from an earlier test, run `git pull` inside it instead of the first two lines.

## 2. Connect

Charge the car, switch it on, and join its Wi-Fi network (`FPV-...`). The internet will stop working; that is normal.
The car accepts **one device only**: join with the computer and keep the phone (and the car's own app) off the car's Wi-Fi.

```
python run_car.py --time 20
```

Nothing is sent to the car yet. Put the car on the board by hand and move it slowly along the road.
**Good:** the yellow line stays on the dashed line, on straights and in bends.

**Measure the delay:** run `python run_car.py --time 60` again and point the car at a phone that shows a running stopwatch.
Take a photo with the phone's stopwatch and the computer window both visible. The difference between the two times is the delay.

From now on add it to every `run_car.py` and `run_web.py` command, for example `--delay 0.25`. Without it the program assumes
0.3 seconds. If you measured more than 0.4: only drive slowly, and tell us.

## 3. Steering and motor, wheels in the air

Hold the car up so the wheels turn freely.

| Command | What must happen |
|---|---|
| `python -m fpv.car --go --wheel 80` | front wheels turn **right** |
| `python -m fpv.car --go --wheel 20` | front wheels turn **left** |
| `python -m fpv.car --go --wheel 50` | front wheels point **straight** |
| `python -m fpv.car --go --speed 20` | wheels roll forward, stop after 2 seconds |

If left and right are swapped, stop here and tell us.

**Turn sharper.** In the first test the car turned too wide and missed a sharp bend. Our program used only half of the steering
range (64 of 127 steps). Hold the car in the air and compare how far the front wheels turn:

```
python -m fpv.car --go --wheel 100
python -m fpv.car --go --wheel 100 --steer-power 80
python -m fpv.car --go --wheel 100 --steer-power 100
python -m fpv.car --go --wheel 100 --steer-power 120
```

Use the **lowest** number after which the wheels do not turn any further, and check `--wheel 0` with it too. Stop if the
steering buzzes, clicks or presses against the body: use a lower number then. **Write it down** (here 100) and add it to every
command below. If more steps do not turn the wheels further at all, tell us.

If the wheels do not roll at 20, try 40, 60, 80, 100.

**More power.** Speed 100 was very slow in the first test because our program held the motor back: it used only 16 of 127
steps. `--power` sets how many steps speed 100 uses. Raise it slowly, first with the wheels in the air, then on the floor with
a lot of free space and a second person ready to catch the car:

```
python -m fpv.car --go --speed 100 --power 24 --seconds 1
```

Then 32, 40, 48. Go up one step at a time and stop as soon as the car feels too fast to catch.
You want a power where the car drives about 50 cm per second. **Write it down** (here 32) and use it in every command below.

**Find the first speed that moves the car** on the board with that power: `--speed 20 --power 32`, then 30, 40 and so on.

**Measure the circle.** Put the car on the floor and let it drive a full circle with your power and steer power:

```
python -m fpv.car --go --wheel 100 --speed 100 --power 32 --steer-power 100 --seconds 5
```

Measure across the circle that the middle of the car's back end drives, in cm.
Turn circle = measured cm x 5.4 / height of the camera lens above the floor. Example: 36 cm, camera at 5 cm: 36 x 5.4 / 5 = 39,
so add `--turn-circle 39`. In the first test it was about 54. The sharp bends need 40 or less, and the pink board about 31.
If you cannot get it that small, tell us: the car will miss the sharpest bends.

**Measure the top speed.** Put a tape measure on the floor and run this twice, once with `--seconds 1` and once with
`--seconds 2`. Measure how far the car went each time.

```
python -m fpv.car --go --speed 100 --power 32 --seconds 2
```

Top speed = (distance after 2 seconds - distance after 1 second) x 5.4 / height of the camera lens above the floor. All in cm.
Example: 70 cm and 25 cm, camera at 5 cm: (70 - 25) x 5.4 / 5 = 49, so add `--top-speed 49`.
Measure again whenever you change the power. If you are not sure, use a **lower** number: too low is safe at low speed, much too
high makes the car leave the road. Without `--top-speed` the program assumes a slow car (15).

## 4. The car stops by itself

Put the car on the board. Use your own power, top speed and delay, and the first speed that moves the car for the last two
numbers (here 30).

```
python run_car.py --go --power 32 --steer-power 100 --turn-circle 39 --top-speed 49 --delay 0.25 --max-speed 30 --min-speed 30 --time 20
```

- Cover the camera with your hand: the car must stop after about 1 second.
- Start again and let the time run out: it must stop after 20 seconds.

Do not go on if one of these fails.

## 5. One slow lap

```
python run_car.py --go --power 32 --steer-power 100 --turn-circle 39 --top-speed 49 --delay 0.25 --max-speed 30 --min-speed 30 --time 60
```

**Good:** one full lap with all wheels inside the two outer lines.
If it swings left and right on straights, add `--max-steer 35`.

## 6. Phone

```
python run_web.py --go --power 32 --steer-power 100 --turn-circle 39 --top-speed 49 --delay 0.25 --max-speed 30 --min-speed 30
```

The phone must **not** join the car's Wi-Fi. Connect it to the computer instead, before you start the program:

- **USB cable (try this first):** Android: turn on "USB tethering". iPhone: turn on "Personal Hotspot".
- **Or the computer's own hotspot:** Windows: Settings > Network > Mobile hotspot, and join it with the phone. Some computers
  cannot do this while they are on the car's Wi-Fi.

Open the address printed for the phone. If there are several, try each one. If the page does not open, allow Python in the
computer's firewall. Press Start, then Stop. Anyone on that network can press these buttons.
If neither way works, open `http://localhost:8000` on the computer itself, and tell us.

## 7. Faster

Raise `--max-speed` by 5 each time and keep `--min-speed` at the slow value. Three clean laps, then raise again.
Aim for `--max-speed 70 --min-speed 45`: that is the fastest pair that was safe in the simulator.
Repeat steps 2 and 5 on every board you have: white #1, white #2 and the printed mat.

## Send back

1. The files named `car_...` from the `out` folder: two videos and a CSV for every run.
2. The power you used, the top speed you measured, the first speed that moves the car, and the highest speed that gave three clean laps, for each board.
3. Which way the wheels turned in step 3.
4. The width of one lane and the height of the camera above the board, in cm.
5. The steer power you chose, the turn circle, and whether the wheels really turned further than with 64.
6. The delay from step 2 (send the photo).
7. How the phone was connected to the computer, and whether the page worked.
8. A phone video of any run that went wrong.

The videos show people in the room. Do not put them in the public GitHub repository.
