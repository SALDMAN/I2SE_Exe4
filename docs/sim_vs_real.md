# Simulator vs. real FPV

![real (left) vs simulator (right)](frames/sim_vs_real.png)

Left: real video `5.mp4` frame 200 with our overlay. Right: simulator frame with the same detector/controller.

**Matched** (from the videos): 848x478 frames, horizon at 53 % height, wide FOV (~100 deg), camera height ~5 cm,
lane width ~340 px at y = 440, white board, black solid edges, black dashed middle line, motion blur, noise and
brightness jitter, steering/motor lag, grey floor outside the board.

**Differs**: simplistic room background (flat gradient instead of people/furniture), perfectly flat board, no
camera roll/pitch/shake, line edges are a bit softer than the real marker lines, both solid lines are always exactly one lane from
the dashed line (hand-drawn boards vary), the board size is unknown so lengths are scaled until lanes look as wide as in the
videos, car dynamics are a kinematic model with guessed constants (wheelbase 9 cm, max steer 30 deg,
max speed 45 cm/s) — to be calibrated against the real car.

## Detector on real frames (hand-labelled)

45 frames, labels drawn in [labels_check.png](frames/labels_check.png). Correct = the dashed line is found within 40 px at image row 382.

| Board | First detector* | Current detector |
|---|---|---|
| White #1 | 22/30 | 28/30 |
| White #1 recoloured pink (no pink video exists) | - | 27/30 |
| Printed mat | 5/15 | 15/15 |

*The first detector followed a lane, not the dashed line, so it was scored on the middle of either lane.
The detector was tuned while looking at these frames, so treat the numbers as slightly optimistic.
Known misses: dashed line almost level in the picture, car already off the road, checkered start line.
Run `python -m tests.test_real_frames` for every frame.
