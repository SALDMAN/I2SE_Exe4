"""Bidirectional closed-loop board map, 2N histogram self-localizer, and Iterative Learning Control (ILC).

Shared identically by the simulator (`run_sim.py` / `fpv/trainer.py`) and the real car (`fpv/live.py` / `run_car.py`).
"""
import json
import math
import os
import tempfile
import numpy as np
from fpv.controller import _road_ahead

MAP_BINS = 120
MAP_VERSION = 1
LOC_MIN_CONF = 0.60
LOC_FULL_CONF = 0.85
PROFILES_DIR = "profiles"


def _circular_smooth(arr, kernel=(0.2, 0.6, 0.2)):
    k = np.asarray(kernel, dtype=np.float64)
    r = len(k) // 2
    padded = np.concatenate([arr[-r:], arr, arr[:r]])
    return np.convolve(padded, k, mode="valid")


def _circular_shift(arr, shift):
    """Fractional forward circular shift of a 1D array using linear interpolation."""
    n = len(arr)
    idx = (np.arange(n, dtype=np.float64) - shift) % n
    i0 = np.floor(idx).astype(np.int64) % n
    i1 = (i0 + 1) % n
    f = idx - np.floor(idx)
    return (1.0 - f) * arr[i0] + f * arr[i1]


def _bend_from_k(k_arr, lap_length_cm):
    """Estimate forward-looking road bend (rad over ~8..30 cm ahead) from a curvature array k(s)."""
    n = len(k_arr)
    bin_cm = max(1.0, float(lap_length_cm) / n)
    b0 = max(1, int(round(8.0 / bin_cm)))
    b1 = max(b0 + 1, int(round(30.0 / bin_cm)))
    out = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    for off in range(b0, b1 + 1):
        out += k_arr[(idx + off) % n] * bin_cm
    return np.clip(out, -2.5, 2.5)


def _curv_from_ground(ground):
    """Estimate signed near curvature (1/cm, + = right) from a ground polyline."""
    if ground is None or len(ground) < 6:
        return 0.0
    i0 = int(np.argmin(np.hypot(*ground.T)))
    g = ground[i0:]
    if len(g) < 6:
        return 0.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(g[:, 0]), np.diff(g[:, 1])))])
    if s[-1] < 12.0:
        return 0.0

    def at(ds):
        return g[min(int(np.searchsorted(s, ds)), len(g) - 1)]

    p0, p1, p2, p3 = at(2.0), at(8.0), at(14.0), at(20.0)
    a1 = math.atan2(p1[0] - p0[0], p1[1] - p0[1])
    a2 = math.atan2(p3[0] - p2[0], p3[1] - p2[1])
    da = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.clip(da / 12.0, -0.12, 0.12))


def map_path(name, profiles_dir=PROFILES_DIR):
    safe = "".join(c for c in name if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError("map name must contain letters or digits")
    return os.path.join(profiles_dir, f"{safe}_map.json")


class BoardMap:
    """120-bin bidirectional board map storing geometric curvature fingerprint and CW/CCW control schedules."""

    def __init__(self, name, lap_length_cm=450.0, k_ref=None, k_far_ref=None, omega_cm_ref=None,
                 k_far_rev=None, k_ref_rev=None, fwd=None, rev=None, laps_learned=0, runs_learned=0,
                 best_lap_s=None, best_lpm=0.0, history=None):
        self.name = str(name)
        self.lap_length_cm = float(lap_length_cm)
        self.k_ref = np.zeros(MAP_BINS, dtype=np.float64) if k_ref is None else np.asarray(k_ref, dtype=np.float64).copy()
        self.k_far_ref = np.zeros(MAP_BINS, dtype=np.float64) if k_far_ref is None else np.asarray(k_far_ref, dtype=np.float64).copy()
        self.omega_cm_ref = np.zeros(MAP_BINS, dtype=np.float64) if omega_cm_ref is None else np.asarray(omega_cm_ref, dtype=np.float64).copy()
        lag = self.cam_lead_bins()
        if k_ref_rev is None:
            self.k_ref_rev = np.roll(-self.omega_cm_ref[::-1], -lag).copy() if lag > 0 else (-self.k_ref[::-1]).copy()
        else:
            self.k_ref_rev = np.asarray(k_ref_rev, dtype=np.float64).copy()
        if k_far_rev is None:
            self.k_far_rev = _bend_from_k(self.k_ref_rev, self.lap_length_cm)
        else:
            self.k_far_rev = np.asarray(k_far_rev, dtype=np.float64).copy()
        self.fwd = self._norm_sched(fwd)
        self.rev = self._norm_sched(rev)
        self.laps_learned = int(laps_learned)
        self.runs_learned = int(runs_learned)
        self.best_lap_s = None if best_lap_s is None else float(best_lap_s)
        self.best_lpm = float(best_lpm)
        self.history = list(history or [])

    def cam_lead_bins(self):
        """Estimated camera lookahead offset (bins) where `k_ref` leads car-centered `omega_cm_ref`."""
        if float(np.dot(self.omega_cm_ref, self.omega_cm_ref)) < 1e-5 or float(np.dot(self.k_ref, self.k_ref)) < 1e-5:
            return 0
        best_lag, best_dot = 0, float(np.dot(self.k_ref, self.omega_cm_ref))
        for lag in range(1, 15):
            d = float(np.dot(self.k_ref, np.roll(self.omega_cm_ref, -lag)))
            if d > best_dot:
                best_dot, best_lag = d, lag
        return best_lag if best_dot > 0.015 else 0

    @staticmethod
    def _norm_sched(s):
        if s is None:
            return {
                "pace": np.full(MAP_BINS, 0.70, dtype=np.float64),
                "steer_ff": np.zeros(MAP_BINS, dtype=np.float64),
                "visits": np.zeros(MAP_BINS, dtype=np.float64),
            }
        return {
            "pace": np.asarray(s["pace"], dtype=np.float64).copy(),
            "steer_ff": np.asarray(s["steer_ff"], dtype=np.float64).copy(),
            "visits": np.asarray(s.get("visits", np.zeros(MAP_BINS)), dtype=np.float64).copy(),
        }

    @classmethod
    def empty(cls, name):
        return cls(name=name)

    def ref_for(self, direction):
        """Return (k_ref, k_far_ref, omega_cm_ref) aligned with forward motion in `direction` ('fwd' or 'rev')."""
        if direction == "rev":
            return self.k_ref_rev, self.k_far_rev, -self.omega_cm_ref[::-1]
        return self.k_ref, self.k_far_ref, self.omega_cm_ref

    def sched_for(self, direction):
        return self.rev if direction == "rev" else self.fwd

    def to_dict(self):
        def _pack(s):
            return {
                "pace": [round(float(v), 4) for v in s["pace"]],
                "steer_ff": [round(float(v), 3) for v in s["steer_ff"]],
                "visits": [int(round(float(v))) for v in s["visits"]],
            }
        return {
            "version": MAP_VERSION,
            "name": self.name,
            "bins": MAP_BINS,
            "lap_length_cm": round(self.lap_length_cm, 2),
            "k_ref": [round(float(v), 6) for v in self.k_ref],
            "k_ref_rev": [round(float(v), 6) for v in self.k_ref_rev],
            "k_far_ref": [round(float(v), 4) for v in self.k_far_ref],
            "k_far_rev": [round(float(v), 4) for v in self.k_far_rev],
            "omega_cm_ref": [round(float(v), 6) for v in self.omega_cm_ref],
            "fwd": _pack(self.fwd),
            "rev": _pack(self.rev),
            "laps_learned": self.laps_learned,
            "runs_learned": self.runs_learned,
            "best_lap_s": None if self.best_lap_s is None else round(self.best_lap_s, 2),
            "best_lpm": round(self.best_lpm, 2),
            "history": self.history[-30:],
        }

    @classmethod
    def from_dict(cls, d):
        def _vec(val):
            if not isinstance(val, list) or len(val) != MAP_BINS:
                return None
            if any(v is None or isinstance(v, bool) for v in val):
                return None
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim != 1 or len(arr) != MAP_BINS or not np.all(np.isfinite(arr)):
                return None
            return arr

        if not isinstance(d, dict):
            return None
        ver = d.get("version")
        if isinstance(ver, bool) or ver != MAP_VERSION:
            return None
        bins = d.get("bins")
        if isinstance(bins, bool) or not isinstance(bins, (int, float)) or int(bins) != MAP_BINS:
            return None
        name = d.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        lap_len = d.get("lap_length_cm")
        if isinstance(lap_len, bool) or not isinstance(lap_len, (int, float)) or not math.isfinite(lap_len) or float(lap_len) <= 0.0:
            return None

        k_ref = _vec(d.get("k_ref"))
        k_far_ref = _vec(d.get("k_far_ref"))
        omega_cm_ref = _vec(d.get("omega_cm_ref"))
        if k_ref is None or k_far_ref is None or omega_cm_ref is None:
            return None
        k_far_rev = None
        if "k_far_rev" in d and d["k_far_rev"] is not None:
            k_far_rev = _vec(d["k_far_rev"])
            if k_far_rev is None:
                return None
        k_ref_rev = None
        if "k_ref_rev" in d and d["k_ref_rev"] is not None:
            k_ref_rev = _vec(d["k_ref_rev"])
            if k_ref_rev is None:
                return None

        def _sched(s):
            if not isinstance(s, dict):
                return None
            pace = _vec(s.get("pace"))
            sff = _vec(s.get("steer_ff"))
            if pace is None or sff is None:
                return None
            vis = np.zeros(MAP_BINS, dtype=np.float64)
            if "visits" in s and s["visits"] is not None:
                vis = _vec(s["visits"])
                if vis is None:
                    return None
            return {"pace": pace, "steer_ff": sff, "visits": vis}

        fwd = _sched(d.get("fwd"))
        rev = _sched(d.get("rev"))
        if fwd is None or rev is None:
            return None

        return cls(
            name=name,
            lap_length_cm=float(lap_len),
            k_ref=k_ref,
            k_far_ref=k_far_ref,
            omega_cm_ref=omega_cm_ref,
            k_far_rev=k_far_rev,
            k_ref_rev=k_ref_rev,
            fwd=fwd,
            rev=rev,
            laps_learned=d.get("laps_learned", 0),
            runs_learned=d.get("runs_learned", 0),
            best_lap_s=d.get("best_lap_s"),
            best_lpm=d.get("best_lpm", 0.0),
            history=d.get("history", []),
        )


def load_map(name, profiles_dir=PROFILES_DIR):
    """Load `profiles/<name>_map.json`; returns None cleanly on missing, empty, corrupt, or wrong-version files."""
    p = map_path(name, profiles_dir)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return BoardMap.from_dict(data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def save_map(board_map, profiles_dir=PROFILES_DIR):
    """Atomically write `board_map` to `profiles/<name>_map.json`."""
    p = map_path(board_map.name, profiles_dir)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p) or ".", prefix=".map_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(board_map.to_dict(), f, indent=2)
        os.replace(tmp, p)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return p


class TrackMapDriver:
    """Online cold-start mapper, 2N bidirectional histogram localizer, feedforward generator, and ILC learner."""

    def __init__(self, board_map=None, name="board", delay=0.68, top_speed=22.0, turn_circle=28.0,
                 min_lap_cm=260.0, target_yaw=36.0, source="sim"):
        self.board_map = board_map
        self.name = board_map.name if board_map is not None else str(name)
        self.delay = float(delay)
        self.top_speed = float(top_speed)
        self.turn_circle = float(turn_circle)
        self.min_lap_cm = float(min_lap_cm)
        self.target_yaw = float(target_yaw)
        self.source = str(source)
        self.reset_episode()

    def reset_episode(self):
        self._bel_fwd = np.full(MAP_BINS, 0.5 / MAP_BINS, dtype=np.float64)
        self._bel_rev = np.full(MAP_BINS, 0.5 / MAP_BINS, dtype=np.float64)
        self._cold_samples = []      # (s_cum, k_near, bend_far, omega_cm, err, wheel, speed, conf, edge_gap)
        self._lap_samples = []       # (bin_idx, dir, err, wheel, speed, conf, v_est, omega_dps, edge_gap, k_near, bend_far, omega_cm)
        self._s_cum = 0.0
        self._cum_yaw_deg = 0.0
        self._closure_best_corr = -1.0
        self._closure_best_s = 0.0
        self._closure_drops = 0
        self._lap_count = 0
        self._s_since_wrap = 0.0
        self._t_since_wrap = 0.0
        self._unwrapped_bins = 0.0
        self._lap_yaw_rad = 0.0
        self._yaw_hist = []
        self._prev_bin = None
        self._last_dir = "fwd"
        self._last_bin = 0
        self._last_loc_conf = 0.0
        self._last_locked_bin = None
        self._last_locked_dir = "fwd"
        self._t_since_locked = 999.0

    def step(self, res, dt, v_est, omega_dps=0.0, wheel=50.0, speed=50.0, edge_gap=None, fit_k=None):
        """Process one frame -> dict(steer_ff, pace_hint, alpha, loc_conf, direction, bin_idx, s_cm, lap, learning_mode)."""
        dt = float(min(0.2, max(1e-3, dt)))
        v_est = float(max(0.0, v_est))
        omega_dps = float(omega_dps)
        conf = float(res.confidence) if res is not None else 0.0
        err = float(res.error) if res is not None else 0.0
        has_ground = res is not None and res.ground is not None and len(res.ground) >= 6

        if fit_k is not None and conf >= 0.40:
            k_near = float(np.clip(fit_k, -0.12, 0.12))
        elif has_ground and conf >= 0.40:
            k_near = _curv_from_ground(res.ground)
        else:
            k_near = 0.0
        bend_far = float(_road_ahead(res.ground)[1]) if (has_ground and conf >= 0.40) else 0.0
        omega_cm = float(np.clip(math.radians(omega_dps) / v_est, -0.15, 0.15)) if v_est >= 4.0 else 0.0

        # Review Focus #3: stationary car (v_est < 1.0 cm/s) never advances bins, corrupts refs, or closes laps
        if v_est < 1.0:
            mode = "mapping" if self.board_map is None else "tracking"
            return dict(
                steer_ff=0.0, pace_hint=None, alpha=0.0, loc_conf=0.0 if self.board_map is None else self._last_loc_conf,
                direction=self._last_dir, bin_idx=self._last_bin,
                s_cm=(self._last_bin / MAP_BINS * self.board_map.lap_length_cm) if self.board_map else self._s_cum,
                lap=self._lap_count, learning_mode=mode,
            )

        ds = v_est * dt
        self._s_cum += ds
        self._t_since_wrap += dt
        self._t_since_locked += dt
        if abs(omega_dps) > 1e-3:
            dyaw_rad = math.radians(omega_dps) * dt
            self._cum_yaw_deg += omega_dps * dt
        else:
            dyaw_rad = k_near * ds
            self._cum_yaw_deg += math.degrees(dyaw_rad)

        # Cold-start Lap 1 mapping mode
        if self.board_map is None:
            self._cold_samples.append((self._s_cum, k_near, bend_far, omega_cm, err, wheel, speed, conf, edge_gap, self._cum_yaw_deg))
            closed = self._try_close_lap()
            if not closed:
                return dict(
                    steer_ff=0.0, pace_hint=None, alpha=0.0, loc_conf=0.0,
                    direction="fwd", bin_idx=0, s_cm=self._s_cum, lap=0, learning_mode="mapping",
                )
            # Just closed Lap 1 and built board_map -> return tracking status immediately!
            return dict(
                steer_ff=0.0, pace_hint=None, alpha=0.0, loc_conf=self._last_loc_conf,
                direction=self._last_dir, bin_idx=self._last_bin,
                s_cm=self._last_bin / MAP_BINS * self.board_map.lap_length_cm,
                lap=self._lap_count, learning_mode="tracking",
            )

        # Tracking mode: 2N bidirectional circular histogram filter
        self._s_since_wrap += ds
        self._lap_yaw_rad += dyaw_rad
        self._yaw_hist.append((ds, dyaw_rad))
        while len(self._yaw_hist) > 5 and sum(x[0] for x in self._yaw_hist) > 150.0:
            self._yaw_hist.pop(0)
        recent_yaw = sum(x[1] for x in self._yaw_hist)
        self._update_belief(ds, k_near, bend_far, omega_cm, conf, v_est, recent_yaw=recent_yaw)

        p_fwd = float(self._bel_fwd.sum())
        direction = "fwd" if p_fwd >= 0.5 else "rev"
        bel_act = self._bel_fwd if direction == "fwd" else self._bel_rev
        i_hat = int(np.argmax(bel_act))
        win_idx = (i_hat + np.arange(-3, 4)) % MAP_BINS
        loc_conf = float(bel_act[win_idx].sum())
        alpha = float(np.clip((loc_conf - LOC_MIN_CONF) / (LOC_FULL_CONF - LOC_MIN_CONF), 0.0, 1.0))

        # Track unwrapped lap progress + closed-loop 350-deg yaw wrap so mid-loop starts & real runs always count laps!
        L = self.board_map.lap_length_cm
        net_fwd = float(self.board_map.omega_cm_ref.sum() * (L / MAP_BINS))
        bin_wrapped = False
        if self._prev_bin is not None and direction == self._last_dir and loc_conf >= 0.50:
            db = ((i_hat - self._prev_bin + MAP_BINS // 2) % MAP_BINS) - MAP_BINS // 2
            if -6 <= db <= 20:
                self._unwrapped_bins += db
            if self._prev_bin > int(0.80 * MAP_BINS) and i_hat < int(0.20 * MAP_BINS):
                bin_wrapped = True
        yaw_wrapped = abs(net_fwd) >= math.pi and abs(self._lap_yaw_rad) >= math.radians(358.0) and self._s_since_wrap >= 0.72 * L
        if (self._unwrapped_bins >= MAP_BINS and self._s_since_wrap >= 0.65 * L) or (bin_wrapped and self._s_since_wrap >= 0.65 * L) or yaw_wrapped:
            if 0.65 * L <= self._s_since_wrap <= 1.40 * L and loc_conf >= 0.70:
                if abs(self._s_since_wrap - L) / L > 0.04:
                    self.board_map.lap_length_cm = 0.65 * L + 0.35 * self._s_since_wrap
                    if float(self.board_map.rev["visits"].sum()) < MAP_BINS:
                        self.board_map.k_far_rev = _bend_from_k(self.board_map.k_ref_rev, self.board_map.lap_length_cm)
            self._lap_count += 1
            self.on_lap_complete(lap_time_s=self._t_since_wrap, source=self.source)
            self._unwrapped_bins = max(0.0, self._unwrapped_bins - MAP_BINS)
            self._lap_yaw_rad = 0.0
            self._s_since_wrap = 0.0
            self._t_since_wrap = 0.0

        self._prev_bin = i_hat
        self._last_dir = direction
        self._last_bin = i_hat
        self._last_loc_conf = loc_conf
        if loc_conf >= 0.45:
            self._last_locked_bin = i_hat
            self._last_locked_dir = direction
            self._t_since_locked = 0.0

        self._lap_samples.append((i_hat, direction, err, wheel, speed, conf, v_est, omega_dps, edge_gap, k_near, bend_far, omega_cm))

        # Lag-compensated feedforward (pre-steer + pre-brake pace) gated by alpha
        steer_ff = 0.0
        pace_hint = None
        if alpha > 0.0:
            bm = self.board_map
            bin_cm = max(1.0, bm.lap_length_cm / MAP_BINS)
            sched = bm.sched_for(direction)
            k_act, _, _ = bm.ref_for(direction)
            v_look = max(v_est, 0.45 * self.top_speed)
            lead_s = int(round(v_look * (self.delay + 0.10) / bin_cm))
            j_s = (i_hat + lead_s) % MAP_BINS
            k_gain = 180.0 if self.source == "real" else 110.0
            ff_cap = 18.0 if self.source == "real" else 15.0
            raw_ff = float(sched["steer_ff"][j_s] + k_gain * k_act[j_s])
            steer_ff = float(alpha * np.clip(raw_ff, -ff_cap, ff_cap))

            # Look ahead to where throttle commands actually take effect (delay + speed-ramp lead)
            # without backward-blocking corner exits
            lead_p = max(1, int(round(v_look * (self.delay + 0.16) / bin_cm)))
            p_idx = (i_hat + np.arange(max(1, lead_p - 1), lead_p + 3)) % MAP_BINS
            pace_hint = float(np.min(sched["pace"][p_idx]))

        return dict(
            steer_ff=steer_ff, pace_hint=pace_hint, alpha=alpha, loc_conf=loc_conf,
            direction=direction, bin_idx=i_hat,
            s_cm=i_hat / MAP_BINS * self.board_map.lap_length_cm,
            lap=self._lap_count, learning_mode="tracking",
        )

    def on_lap_complete(self, lap_time_s=None, source="sim"):
        """Apply Iterative Learning Control (ILC) over the completed lap's per-bin telemetry."""
        if self.board_map is None or len(self._lap_samples) < 20:
            self._lap_samples.clear()
            return {}
        bm = self.board_map
        direction = self._last_dir
        sched = bm.sched_for(direction)
        bin_cm = max(1.0, bm.lap_length_cm / MAP_BINS)

        # Group samples by bin for the active direction
        by_bin = [[] for _ in range(MAP_BINS)]
        for row in self._lap_samples:
            if row[1] == direction:
                by_bin[int(row[0]) % MAP_BINS].append(row)

        delta_p = np.zeros(MAP_BINS, dtype=np.float64)
        new_ff = sched["steer_ff"].copy()
        min_gap_lap = 99.0
        max_err_lap = 0.0
        visited_bins = 0
        for i, rows in enumerate(by_bin):
            if not rows:
                continue
            visited_bins += 1
            errs = np.array([r[2] for r in rows], dtype=np.float64)
            ws = np.array([r[3] for r in rows], dtype=np.float64)
            confs = np.array([r[5] for r in rows], dtype=np.float64)
            vs = np.array([r[6] for r in rows], dtype=np.float64)
            oms = np.array([abs(r[7]) for r in rows], dtype=np.float64)
            gaps = [r[8] for r in rows if r[8] is not None]

            max_err = float(np.max(np.abs(errs)))
            mean_err = float(np.mean(errs))
            sat_frac = float(np.mean(np.abs(ws - 50.0) >= 47.0))
            min_conf = float(np.min(confs))
            mean_v = float(np.mean(vs))
            max_yaw = float(np.max(oms))
            min_gap = float(min(gaps)) if gaps else None

            max_err_lap = max(max_err_lap, max_err)
            if min_gap is not None:
                min_gap_lap = min(min_gap_lap, min_gap)

            # Composite bin stress in [0, 1] with hysteresis hold-band [0.30, 0.55) to prevent crash oscillation
            if min_gap is not None:
                # Simulator has exact physical road margin (`edge_gap`):
                # gap >= 1.30 cm -> clean (<0.30, speed up); 0.85..1.30 cm -> hold; gap <= 0.85 cm -> back off.
                # Do NOT false-penalize full wheel lock (`sat_frac`) in a clean hairpin with >1.3 cm margin!
                s_gap = max(0.0, (1.75 - min_gap) / 1.65)
                s_err = max(0.0, (max_err - 0.34) / 0.25)
                s_sat = 0.0
                s_conf = max(0.0, (0.35 - min_conf) / 0.30)
                s_yaw = 0.0
            else:
                s_gap = 0.0
                s_err = max(0.0, (max_err - 0.26) / 0.24)
                s_sat = max(0.0, (sat_frac - 0.55) / 0.45)
                s_conf = max(0.0, (0.48 - min_conf) / 0.35)
                s_yaw = max(0.0, (max_yaw - 1.45 * self.target_yaw) / max(self.target_yaw, 15.0)) if self.target_yaw > 0 else 0.0
            stress = min(1.0, max(s_err, s_sat, s_conf, s_yaw, s_gap))

            if stress < 0.30:
                if min_gap is None:
                    up_step = 0.10
                else:
                    up_step = 0.07 if sched["visits"][i] <= 4.0 else 0.03
                delta_p[i] = max(delta_p[i], up_step)
            elif stress >= 0.55:
                # Apply backoff over physical deceleration distance only (step() already adds transport `delay`)
                brk_w = max(3, int(round(mean_v * 0.35 / bin_cm)))
                drop = 0.10 if min_gap is None else 0.09
                for off in range(brk_w + 1):
                    j = (i - off) % MAP_BINS
                    taper = 0.5 + 0.5 * (1.0 - off / max(1, brk_w))
                    delta_p[j] = min(delta_p[j], -drop * taper)

            # Gentle, heavily damped causal steering feedforward ILC with deadband (never winds up against Motion.correct)
            lead_i = int(round(mean_v * self.delay / bin_cm))
            act = (i - lead_i) % MAP_BINS
            err_adj = mean_err if abs(mean_err) >= 0.06 else 0.0
            new_ff[act] = float(np.clip(0.85 * new_ff[act] + 9.0 * np.clip(err_adj, -0.35, 0.35), -12.0, 12.0))
            sched["visits"][i] += 1.0

            # Slow geometry EMA on clean frames (faster initial lock for rev's measured k_ref_rev & k_far_rev)
            mean_conf = float(np.mean(confs))
            if mean_conf >= 0.75:
                beta = 0.12
                mk = float(np.mean([r[9] for r in rows]))
                mb = float(np.mean([r[10] for r in rows]))
                mo = float(np.mean([r[11] for r in rows]))
                if direction == "fwd":
                    bm.k_ref[i] = (1.0 - beta) * bm.k_ref[i] + beta * mk
                    bm.k_far_ref[i] = (1.0 - beta) * bm.k_far_ref[i] + beta * mb
                    bm.omega_cm_ref[i] = (1.0 - beta) * bm.omega_cm_ref[i] + beta * mo
                else:
                    ci = MAP_BINS - 1 - i
                    beta_rev = 0.60 if sched["visits"][i] <= 2.0 else beta
                    bm.k_ref_rev[i] = (1.0 - beta_rev) * bm.k_ref_rev[i] + beta_rev * mk
                    bm.k_far_rev[i] = (1.0 - beta_rev) * bm.k_far_rev[i] + beta_rev * mb
                    bm.omega_cm_ref[ci] = (1.0 - beta) * bm.omega_cm_ref[ci] + beta * (-mo)

        sched["pace"] = np.clip(sched["pace"] + _circular_smooth(delta_p, (0.1, 0.2, 0.4, 0.2, 0.1)), 0.0, 1.0)
        sched["steer_ff"] = np.clip(_circular_smooth(new_ff, (0.2, 0.6, 0.2)), -12.0, 12.0)
        bm.laps_learned += 1

        lpm = (60.0 / lap_time_s) if (lap_time_s is not None and lap_time_s > 2.0) else 0.0
        if lap_time_s is not None and lap_time_s > 2.0 and visited_bins >= int(0.30 * MAP_BINS):
            if bm.best_lap_s is None or lap_time_s < bm.best_lap_s:
                bm.best_lap_s = float(lap_time_s)
                bm.best_lpm = float(lpm)
            bm.history.append({
                "dir": direction,
                "lap_s": round(float(lap_time_s), 2),
                "lpm": round(float(lpm), 2),
                "min_gap_cm": None if min_gap_lap > 50.0 else round(min_gap_lap, 2),
                "max_err": round(max_err_lap, 3),
                "source": str(source),
            })
            bm.history = bm.history[-30:]

        self._lap_samples.clear()
        return dict(direction=direction, lap_s=lap_time_s, lpm=lpm, visited_bins=visited_bins, max_err=max_err_lap)

    def record_crash(self, source="sim", window_cm=65.0):
        """Penalize `pace` across the `window_cm` approach bins leading into the failure bin."""
        if self.board_map is None or self._last_locked_bin is None or self._t_since_locked > 2.0:
            return False
        bm = self.board_map
        direction = self._last_locked_dir
        sched = bm.sched_for(direction)
        bin_cm = max(1.0, bm.lap_length_cm / MAP_BINS)
        n_bins = max(4, int(round(float(window_cm) / bin_cm)))
        b0 = int(self._last_locked_bin)
        for off in range(n_bins + 1):
            j = (b0 - off) % MAP_BINS
            taper = 0.5 + 0.5 * (1.0 - off / max(1, n_bins))
            sched["pace"][j] = float(np.clip(sched["pace"][j] - 0.20 * taper, 0.0, 1.0))
            sched["steer_ff"][j] *= 0.5
        return True

    def finish_run(self, off_track=False, source="sim", already_penalized=False, allow_partial=True):
        """Finalize a run: apply crash backoff if `off_track`, or partial clean update if >=25% lap driven."""
        info = dict(off_track=bool(off_track), crash_penalized=False, laps_learned=0)
        if self.board_map is None:
            return info
        if off_track:
            info["crash_penalized"] = True if already_penalized else self.record_crash(source=source)
        elif allow_partial and len(self._lap_samples) >= 40:
            bins_seen = len({int(r[0]) for r in self._lap_samples if r[1] == self._last_dir})
            if bins_seen >= int(0.25 * MAP_BINS):
                self.on_lap_complete(lap_time_s=None, source=source)
        self.board_map.runs_learned += 1
        info["laps_learned"] = self.board_map.laps_learned
        info["runs_learned"] = self.board_map.runs_learned
        return info

    def _try_close_lap(self):
        win_cm = 100.0
        if self._s_cum < self.min_lap_cm + win_cm or len(self._cold_samples) < 60:
            return False
        arr = np.asarray([(x[0], x[1], x[2], x[3], x[9]) for x in self._cold_samples], dtype=np.float64)
        s_vals = arr[:, 0]
        # Planar closed loop (Turning Tangents theorem): net heading across the candidate loop [0..L]
        # AND across [win_cm..s_cum] must both be near +/-360 deg (prevents premature closure on an earlier corner!)
        s_cand_end = s_vals[-1] - win_cm
        yaw_win0 = float(np.interp(s_vals[0] + win_cm, s_vals, arr[:, 4]))
        yaw_cand = float(np.interp(s_cand_end, s_vals, arr[:, 4]))
        net_loop = abs(yaw_cand - arr[0, 4])
        net_win = abs(arr[-1, 4] - yaw_win0)
        if not (315.0 <= net_loop <= 425.0 and 315.0 <= net_win <= 425.0):
            return False

        step_cm = 2.0
        s_grid = np.arange(s_vals[0], s_vals[-1], step_cm)
        w_pts = int(round(win_cm / step_cm))
        if len(s_grid) < w_pts * 2 + 20:
            return False
        kg = np.interp(s_grid, s_vals, arr[:, 1])
        bg = np.interp(s_grid, s_vals, arr[:, 2])
        feat = np.stack([kg / 0.04, bg / 0.50], axis=1)
        a = feat[:w_pts].ravel()
        b = feat[-w_pts:].ravel()
        denom = float(np.dot(a, a) + np.dot(b, b))
        if denom < 1e-3:
            return False
        # Amplitude-sensitive similarity in [-1, 1] (equals 1.0 iff a == b)
        sim = float(2.0 * np.dot(a, b) / denom)
        if sim > self._closure_best_corr:
            self._closure_best_corr = sim
            self._closure_best_s = float(self._s_cum)
            self._closure_drops = 0
        elif self._closure_best_corr >= 0.72:
            self._closure_drops += 1

        if self._closure_best_corr >= 0.72 and (self._closure_drops >= 3 or (self._closure_best_corr >= 0.90 and self._closure_drops >= 1)):
            lap_len = max(self.min_lap_cm, self._closure_best_s - win_cm)
            self._build_map_from_cold(lap_len)
            return True
        return False

    def _build_map_from_cold(self, lap_len):
        arr = np.asarray([(x[0], x[1], x[2], x[3]) for x in self._cold_samples], dtype=np.float64)
        s_vals = arr[:, 0]
        s0 = s_vals[0]
        s_bins = np.linspace(s0, s0 + lap_len, MAP_BINS, endpoint=False)
        k_ref = _circular_smooth(np.interp(s_bins, s_vals, arr[:, 1]))
        k_far_ref = _circular_smooth(np.interp(s_bins, s_vals, arr[:, 2]))
        omega_ref = _circular_smooth(np.interp(s_bins, s_vals, arr[:, 3]))

        # Initialize curvature-derived pace for both directions
        k_mag = _circular_smooth(_circular_smooth(np.abs(k_ref)))
        pace_fwd = np.clip(0.95 - 7.5 * k_mag, 0.35, 0.95)
        pace_rev = pace_fwd[::-1].copy()

        bm = BoardMap(
            name=self.name,
            lap_length_cm=lap_len,
            k_ref=k_ref,
            k_far_ref=k_far_ref,
            omega_cm_ref=omega_ref,
            fwd={"pace": pace_fwd, "steer_ff": np.zeros(MAP_BINS), "visits": np.ones(MAP_BINS)},
            rev={"pace": pace_rev, "steer_ff": np.zeros(MAP_BINS), "visits": np.zeros(MAP_BINS)},
            laps_learned=1,
        )
        self.board_map = bm
        self._lap_count = 1

        # Seed belief sharply around current post-closure position along fwd loop
        s_now = (self._s_cum - s0) % lap_len
        b_now = int(round((s_now / lap_len) * MAP_BINS)) % MAP_BINS
        self._bel_fwd = np.full(MAP_BINS, 0.05 / MAP_BINS, dtype=np.float64)
        self._bel_rev = np.full(MAP_BINS, 0.05 / MAP_BINS, dtype=np.float64)
        for off, w in ((-2, 0.08), (-1, 0.20), (0, 0.34), (1, 0.20), (2, 0.08)):
            self._bel_fwd[(b_now + off) % MAP_BINS] += w
        tot = self._bel_fwd.sum() + self._bel_rev.sum()
        self._bel_fwd /= tot
        self._bel_rev /= tot
        self._prev_bin = b_now
        self._last_bin = b_now
        self._last_dir = "fwd"
        self._last_loc_conf = float(self._bel_fwd[(b_now + np.arange(-3, 4)) % MAP_BINS].sum())
        self._s_since_wrap = s_now
        self._t_since_wrap = 0.0
        self._cold_samples.clear()

    def _update_belief(self, ds, k_near, bend_far, omega_cm, conf, v_est, recent_yaw=0.0):
        bm = self.board_map
        bin_cm = max(1.0, bm.lap_length_cm / MAP_BINS)
        d_bins = ds / bin_cm

        # Predict: fractional shift + motion-scaled circular diffusion (absorbs +/-15% speed drift without over-blurring straights)
        w = min(0.14, 0.015 + 0.14 * d_bins)
        blur = (w, 1.0 - 2.0 * w, w)
        self._bel_fwd = _circular_smooth(_circular_shift(self._bel_fwd, d_bins), blur)
        self._bel_rev = _circular_smooth(_circular_shift(self._bel_rev, d_bins), blur)

        # Measurement likelihood across both fwd and rev hypotheses
        log_f = np.zeros(MAP_BINS, dtype=np.float64)
        log_r = np.zeros(MAP_BINS, dtype=np.float64)
        kf, bf, of = bm.ref_for("fwd")
        kr, br, or_ = bm.ref_for("rev")
        has_om = float(np.dot(bm.omega_cm_ref, bm.omega_cm_ref)) > 1e-5 and v_est >= 4.0
        rev_cal = float(bm.rev["visits"].sum()) >= MAP_BINS or bm.cam_lead_bins() == 0
        used = False
        if conf >= 0.45:
            dk_f = np.minimum(((k_near - kf) / 0.032) ** 2, 9.0)
            dk_r = np.minimum(((k_near - kr) / 0.032) ** 2, 9.0)
            wk = 0.16 if has_om else 0.24
            log_f -= wk * dk_f
            log_r -= wk * dk_r
            if rev_cal or not has_om:
                db_f = np.minimum(((bend_far - bf) / 0.40) ** 2, 9.0)
                db_r = np.minimum(((bend_far - br) / 0.40) ** 2, 9.0)
                log_f -= 0.14 * db_f
                log_r -= 0.14 * db_r
            used = True
        if has_om:
            do_f = np.minimum(((omega_cm - of) / 0.030) ** 2, 9.0)
            do_r = np.minimum(((omega_cm - or_) / 0.030) ** 2, 9.0)
            log_f -= 0.30 * do_f
            log_r -= 0.30 * do_r
            net_fwd = float(bm.omega_cm_ref.sum() * bin_cm)
            if abs(net_fwd) >= math.pi and abs(recent_yaw) >= 1.1:
                if recent_yaw * net_fwd > 0:
                    log_r -= 0.45
                else:
                    log_f -= 0.45
            used = True

        contradicted = False
        if used:
            m = max(float(log_f.max()), float(log_r.max()))
            if self._last_loc_conf >= 0.60:
                peak_ll = float(log_f[self._last_bin]) if self._last_dir == "fwd" else float(log_r[self._last_bin])
                contradicted = (peak_ll < m - 1.2)
            self._bel_fwd *= np.exp(log_f - m)
            self._bel_rev *= np.exp(log_r - m)

        # Adaptive escape floor: tiny when tracking cleanly, boosted on contradiction for fast kidnapped-car recovery
        floor_scale = 0.015 if contradicted else 0.0012
        floor = floor_scale / (2.0 * MAP_BINS)
        self._bel_fwd = self._bel_fwd + floor
        self._bel_rev = self._bel_rev + floor
        tot = float(self._bel_fwd.sum() + self._bel_rev.sum())
        if tot > 0.0 and math.isfinite(tot):
            self._bel_fwd /= tot
            self._bel_rev /= tot
        else:
            self._bel_fwd.fill(0.5 / MAP_BINS)
            self._bel_rev.fill(0.5 / MAP_BINS)
