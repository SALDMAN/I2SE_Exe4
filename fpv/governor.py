"""Real-time closed-loop SpeedGovernor using live camera ground speed + yaw (<0.7 ms/frame).

Because the RC car's motor sits on a steep 2-step battery-dependent cliff and faces varying rolling
resistance (front-tire turning drag + wavy board ripples), no single fixed throttle holds a uniform
speed across the whole board.

SpeedGovernor combines two fast visual measurements:
1. Above-horizon horizontal phase correlation -> live corner yaw rate (`omega_dps`, deg/s).
2. Bird's-eye road-marking Sobel-Y phase correlation -> live forward ground speed (`speed_cms`, cm/s),
   active everywhere on the board (straights, ripples, AND turns) when `target_speed_cms > 0`.

It outputs a continuous fractional `step_offset` (driven by RealCar's Sigma-Delta PWM) to hold a
steady, uniform speed across straights, corners, ripples, and battery states.
"""
import math
import cv2
import numpy as np
from fpv.detector import F, H, HORIZON, W, _to_image

# Strictly-in-FOV bird's-eye ground patch for forward speed: x in [-9, +9] cm, z in [12, 32] cm
_GX_MAX, _GZ_MIN, _GZ_MAX = 9.0, 12.0, 32.0
_GW, _GH = 48, 50
_CELL_G = (_GZ_MAX - _GZ_MIN) / _GH   # 0.4 cm/px


class SpeedGovernor:
    """Closed-loop throttle step offset controller driven by live camera speed and yaw."""

    def __init__(self, target_yaw_dps=34.0, delay=0.70, min_offset=-3.0, max_offset=1.5,
                 target_speed_cms=0.0, turn_radius=22.0):
        self.target_yaw_dps = float(target_yaw_dps)
        self.target_speed_cms = float(target_speed_cms)
        self.turn_radius = max(5.0, float(turn_radius))
        self.delay = float(delay)
        self.min_offset = float(min_offset)
        self.max_offset = float(max_offset)
        self.step_offset = 0.0
        self._extra_cut = 0.0
        self._ff_step = 0.0
        self.omega_dps = 0.0
        self.speed_cms = 0.0
        self._prev_bg = None
        self._prev_gnd = None
        self._prev_t = None
        self._t0 = None
        self._cmds = []   # (time, wheel, speed)

        gx, gz = np.meshgrid(np.linspace(-_GX_MAX, _GX_MAX, _GW), np.linspace(_GZ_MAX, _GZ_MIN, _GH))
        u, v = _to_image(gx, gz)
        self._gmx, self._gmy = u.astype(np.float32), v.astype(np.float32)
        self._gker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._gwin = cv2.createHanningWindow((_GW, _GH), cv2.CV_32F)

    def reset(self):
        self.step_offset = 0.0
        self._extra_cut = 0.0
        self._ff_step = 0.0
        self.omega_dps = 0.0
        self.speed_cms = 0.0
        self._prev_bg = None
        self._prev_gnd = None
        self._prev_t = None
        self._t0 = None
        self._cmds.clear()

    def record_command(self, wheel, speed, now):
        """Record the (wheel, speed) command sent at `now` for delay-aligned comparison."""
        if self._t0 is None and speed > 0:
            self._t0 = now
        self._cmds.append((now, float(wheel), float(speed)))
        cutoff = now - self.delay - 0.6
        while len(self._cmds) > 2 and self._cmds[1][0] < cutoff:
            self._cmds.pop(0)

    def _delayed_command(self, now):
        target_t = now - self.delay
        if not self._cmds or self._cmds[0][0] > target_t + 0.15:
            return None
        w, s = self._cmds[0][1], self._cmds[0][2]
        for t, cw, cs in self._cmds:
            if t <= target_t:
                w, s = cw, cs
            else:
                break
        return w, s

    def update(self, frame, now, pace_hint=None, pace_alpha=0.0):
        """Measure live yaw & ground speed from `frame` and update `step_offset`. Returns effective step offset."""
        if frame is None or (self.target_yaw_dps <= 0 and self.target_speed_cms <= 0):
            return 0.0

        dt = 0.04 if self._prev_t is None else max(0.015, now - self._prev_t)
        self._prev_t = now
        gap_too_wide = dt > 0.14
        dt_ctrl = min(0.14, dt)

        h, w = frame.shape[:2]
        top_h = max(24, int(h * (HORIZON - 0.06)))
        small = cv2.resize(cv2.cvtColor(frame[:top_h, :], cv2.COLOR_BGR2GRAY), (160, 40),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev_bg is not None and not gap_too_wide:
            (dx, _), resp = cv2.phaseCorrelate(self._prev_bg, small)
            if resp >= 0.08:
                f_small = F * (160.0 / W)
                inst_omega = math.degrees(-dx / f_small) / dt
                if abs(inst_omega) <= 180.0:
                    alpha = min(1.0, dt / 0.22)
                    self.omega_dps = (1.0 - alpha) * self.omega_dps + alpha * inst_omega
        self._prev_bg = small

        if self.target_speed_cms > 0:
            fr = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR) if (w, h) != (W, H) else frame
            gnd = cv2.cvtColor(cv2.remap(fr, self._gmx, self._gmy, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
            # Combine blackhat + tophat so both dark lines (white/pink) and light lines (dark mat) track
            lines = (cv2.morphologyEx(gnd, cv2.MORPH_BLACKHAT, self._gker).astype(np.float32)
                     + cv2.morphologyEx(gnd, cv2.MORPH_TOPHAT, self._gker).astype(np.float32))
            gy = np.abs(cv2.Sobel(lines, cv2.CV_32F, 0, 1, ksize=3))
            if self._prev_gnd is not None and not gap_too_wide:
                (_, dy), g_resp = cv2.phaseCorrelate(self._prev_gnd, gy, self._gwin)
                if g_resp >= 0.12:
                    inst_v = (dy * _CELL_G) / dt
                    if -4.0 <= inst_v <= 70.0:
                        a_v = min(1.0, dt / 0.28)
                        self.speed_cms = (1.0 - a_v) * self.speed_cms + a_v * max(0.0, inst_v)
            self._prev_gnd = gy

        return self.update_from_motion(
            self.omega_dps,
            self.speed_cms if self.target_speed_cms > 0 else None,
            now,
            dt_ctrl,
            pace_hint=pace_hint,
            pace_alpha=pace_alpha,
        )

    def update_from_omega(self, omega_dps, now, dt=0.04):
        """Yaw-only closed-loop update (directly usable in tests)."""
        return self.update_from_motion(omega_dps, None, now, dt)

    def update_from_motion(self, omega_dps, speed_cms, now, dt=0.04, pace_hint=None, pace_alpha=0.0):
        """Core closed-loop update given smoothed `omega_dps` and optional `speed_cms`."""
        self.omega_dps = float(omega_dps)
        if speed_cms is not None:
            self.speed_cms = float(speed_cms)
        meas = abs(self.omega_dps)
        cruise_mode = speed_cms is not None and self.target_speed_cms > 0

        # In turns, bird's-eye Sobel-Y underestimates forward speed; lower-bound using arc speed |omega|*R
        v_eff = max(self.speed_cms, abs(math.radians(self.omega_dps)) * self.turn_radius) if cruise_mode else 0.0

        delayed = self._delayed_command(now)
        launched = self._t0 is not None and (now - self._t0) >= self.delay + 0.35

        v_tgt = self.target_speed_cms
        y_base = self.target_yaw_dps
        ff_raw = 0.0
        if pace_hint is not None and pace_alpha > 0.0 and cruise_mode:
            p = float(np.clip(pace_hint, 0.0, 1.0))
            a = float(np.clip(pace_alpha, 0.0, 1.0))
            v_tgt = self.target_speed_cms * (1.0 + a * (-0.32 + 0.97 * p))
            y_base = self.target_yaw_dps * (1.0 + a * (-0.20 + 0.50 * p))
            ff_raw = a * float(np.clip((p - 0.5) * 2.4, -1.20, 0.90))

        # Lag-damped proportional response + emergency stiction-breakaway anti-windup
        yaw_ratio = (meas / y_base) if y_base > 0 else 0.0
        spd_ratio = (v_eff / v_tgt) if cruise_mode else 0.0
        base_yaw_ratio = (meas / self.target_yaw_dps) if self.target_yaw_dps > 0 else 0.0
        base_spd_ratio = (v_eff / self.target_speed_cms) if cruise_mode else 0.0
        hard_peak = max(base_yaw_ratio, base_spd_ratio)
        peak_ratio = max(yaw_ratio, spd_ratio, hard_peak if hard_peak > 1.60 else 0.0)
        turning_ok = y_base > 0 and meas >= 0.60 * y_base
        if peak_ratio > 1.60:
            self._extra_cut = -1.00
            if self.step_offset > 0.0:
                self.step_offset = 0.0
        elif peak_ratio > 1.35:
            self._extra_cut = -0.55
            if self.step_offset > 0.0:
                self.step_offset = max(0.0, self.step_offset - 2.5 * dt)
        elif cruise_mode and spd_ratio > 1.16:
            self._extra_cut = -min(0.45, 0.85 * (spd_ratio - 1.16))
        elif launched and cruise_mode and spd_ratio < 0.76 and not turning_ok:
            # Only boost after launch spin-up (delay + 0.35 s) so t=0 never fires a dragster boost
            self._extra_cut = min(0.25, 0.35 * (0.76 - spd_ratio))
        else:
            self._extra_cut = 0.0

        # Suppress positive map feedforward during overspeed, pre-launch, or active turning
        if ff_raw > 0.0 and (peak_ratio > 1.35 or not launched or turning_ok):
            ff_raw = 0.0
        self._ff_step = ff_raw

        if delayed is not None:
            w_del, s_del = delayed
            steer_mag = abs(w_del - 50.0)
            if s_del >= 25.0:
                if cruise_mode:
                    # Bounded slow integral trim: handles fresh-to-low batteries (-2.2..+0.55)
                    # and never boosts positive once turning cleanly (>= 60% target_yaw)
                    i_min = max(self.min_offset, -2.2)
                    i_max = min(self.max_offset, 0.55)
                    if v_eff > 1.18 * v_tgt:
                        over = min(1.5, (v_eff - 1.18 * v_tgt) / max(v_tgt, 4.0))
                        self.step_offset = max(i_min, self.step_offset - 0.60 * over * dt)
                    elif v_eff < 0.85 * v_tgt:
                        # Release trapped negative straight-line brake crisply back to 0 in slow turns,
                        # but never boost positive (> 0) during launch or once turning cleanly (>= 60% target_yaw)
                        if self.step_offset < 0.0 and (y_base <= 0 or meas < 0.90 * y_base):
                            under = min(1.0, max(0.35, (0.85 * v_tgt - v_eff) / max(v_tgt, 4.0)))
                            self.step_offset = min(0.0, self.step_offset + 0.85 * under * dt)
                        elif launched and v_eff < 0.78 * v_tgt and not turning_ok:
                            under = min(1.0, (0.78 * v_tgt - v_eff) / max(v_tgt, 4.0))
                            self.step_offset = min(i_max, self.step_offset + 0.65 * under * dt)
                    if y_base > 0 and steer_mag >= 20.0:
                        y_tgt = y_base * min(1.0, steer_mag / 40.0)
                        if meas > 1.20 * y_tgt:
                            over = min(1.5, (meas - 1.20 * y_tgt) / max(y_tgt, 10.0))
                            self.step_offset = max(i_min, self.step_offset - 0.65 * over * dt)
                elif y_base > 0 and steer_mag >= 20.0:
                    target = y_base * min(1.0, steer_mag / 40.0)
                    if meas > 1.20 * target:
                        over = min(1.5, (meas - 1.20 * target) / max(target, 10.0))
                        self.step_offset = max(self.min_offset, self.step_offset - 1.0 * over * dt)
                    elif meas < 0.72 * target and steer_mag >= 22.0:
                        under = min(1.0, (0.72 * target - meas) / max(target, 10.0))
                        self.step_offset = min(self.max_offset, self.step_offset + 0.60 * under * dt)

        return self.effective_offset()

    def effective_offset(self):
        total = self.step_offset + self._extra_cut + self._ff_step
        if self.target_speed_cms > 0:
            hi_cap = 1.40 if self._ff_step > 0.0 else 0.55
            lo, hi = max(self.min_offset, -2.6), min(self.max_offset, hi_cap)
            return max(lo, min(hi, total))
        return max(self.min_offset, min(self.max_offset, total))
