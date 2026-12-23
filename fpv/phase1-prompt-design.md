# Phase 1 Claude Prompt — Short Design

## Intent & Why
Create a ready-to-use prompt for **Claude Code** (running inside the user's currently empty local repository, with the `my-car-control` starting repo and downloaded Google Drive FPV videos available locally) to implement **Phase 1 (the preliminary gate)** of `I2SE_Exe4.docx.pdf` so the team can demonstrate the required deliverables and receive the physical mini RC car.

## Size
**Small, self-contained deliverable** — one structured prompt file (targeting a multi-file Python implementation by Claude).

## Goals
1. **Grounded Discovery First:** Instruct Claude to inspect `my-car-control` and sample frames/metadata from the local Drive FPV videos (resolution, FPS, camera tilt/FOV, track colors, lighting) before writing simulator or vision code.
2. **Pure Python FPV Simulator (Primary Focus):** Build a Python FPV simulator whose perspective, track mat appearance, and `Wheel`/`Speed` physics match the physical FPV videos as closely as possible.
3. **Shared OpenCV Vision & Control Loop:** Implement a real-time lane-center detector (drawn in yellow) and `Wheel`/`Speed` control overlay (`0–100%`, `50%` straight, no reverse needed) plus autonomous driving loop that runs on **both**:
   - The Python FPV simulator (autonomous driving demo)
   - The real Drive FPV videos (real-time overlay generation)
4. **Recording & Exports:** Save Original video, Overlay video, and a CSV file (`time, frame, wheel, speed`) at the original video frame rate.
5. **Required Phase-1 Documentation:** Generate `README.md` (problem, scope, KISS setup/run guide for non-CS students), `SRS.md` (Software Requirements Specification), and a short technical review comparing related simulations (`docs/simulation_review.md`).
6. **Phase-2 Readiness:** Keep a clean control/video interface boundary aligned with `my-car-control` so the real car and KISS web UI can plug in during Phase 2 without rewriting the vision/control core.

## Non-Goals & Anti-Goals
- **Non-goals (deferred to Phase 2):** Live hardware RC car connection, smartphone web application, physical 1-minute class race tuning, and final race results write-up.
- **Anti-goals:**
  - Heavy external simulator dependencies (Webots, Unity, Carla) that break KISS for non-CS students.
  - Guessing `my-car-control` APIs or video geometry without inspecting the provided files first.
  - Over-engineered deep learning pipelines requiring large labeled datasets when fast, transparent classical CV + PID/pure-pursuit works reliably.

## Constraints
- **Stack:** Pure Python (`OpenCV`, `NumPy`, and a lightweight Python renderer such as `Pygame` / `Panda3D` / calibrated perspective projection).
- **Controls:** `Wheel` (0–100%, 50% forward) and `Speed` (0–100%, no reverse).
- **Outputs:** Must produce Original video, Overlay video, and `<time, frame, wheel, speed>` CSV at original FPS.
- **Audience:** KISS setup and usage suitable for non-CS students.

## Approaches Considered & Choice
- **Approach 1:** Three.js Web Simulator + Python/OpenCV over WebSocket — closest 3D web look, but adds two runtimes and frontend/WebSocket glue.
- **Approach 2 (Chosen):** **Pure Python Stack (Python FPV Sim + OpenCV) + `SRS.md` & `README.md`** — single-language setup (`pip install` + `python`), fastest for Claude to build, test headless, and export overlay videos + CSVs directly.
- **Approach 3:** Adapt an existing simulator (DonkeyCar / Webots) — rich physics, but heavy installation friction clashes with KISS.

## Left to the Prompt Authoring Step
- Exact structure and step-by-step instructions in the prompt (including where the user places the Drive videos and `my-car-control` folder, and mandatory verification checks Claude must run before claiming Phase 1 is complete).
