# Simulator vs. real FPV

![real (left) vs simulator (right)](frames/sim_vs_real.png)

Left: real video `5.mp4` frame 200 with our overlay. Right: simulator frame with the same detector/controller.

**Matched** (from the videos): 848x478 frames, horizon at 53 % height, wide FOV (~100 deg), camera height ~5 cm,
lane width ~340 px at y = 440, white board, black solid edges, black dashed middle line, motion blur, noise and
brightness jitter, steering/motor lag, grey floor outside the board.

**Differs**: simplistic room background (flat gradient instead of people/furniture), perfectly flat board, no
camera roll/pitch/shake, simulator track is our own closed loop (ellipse-like with a mild S-bend), line edges are a bit softer
than the real marker lines, car dynamics are a kinematic model with guessed constants (wheelbase 9 cm, max steer 30 deg,
max speed 45 cm/s) — to be calibrated against the real car in Phase 2.
