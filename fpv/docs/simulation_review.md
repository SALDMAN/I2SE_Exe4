# Technical review: related FPV / driving simulators

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **Custom Python (OpenCV/NumPy ground-plane renderer)** | One language, `pip install`, headless, fast, we match camera height/FOV/horizon and track look exactly | Not a full 3D engine; flat ground only | **Chosen** |
| DonkeyCar sim (Unity) | Ready-made RC-car sim, gym API | Large Unity binary, different camera/track look, setup friction | Rejected (KISS) |
| Webots | Realistic physics, many robots | Heavy install, separate runtime, steep learning curve for non-CS | Rejected |
| CARLA / AirSim | Photorealistic | GPU + tens of GB, built for full-size cars/drones | Rejected |
| Three.js web sim + Python over WebSocket | Nice 3D, runs in a browser | Two runtimes and glue code | Rejected for Phase 1; possible for Phase 2 UI |
| Pygame top-down | Trivial | Not FPV, no perspective match | Rejected |

Reasons: the real track is flat (white board, black lines) and the camera is a fixed, low, forward-looking FPV camera, so a
ground-plane inverse-perspective render reproduces the real view well. The car is a kinematic bicycle with steering and
motor lag, which is adequate at mini-car speeds.
