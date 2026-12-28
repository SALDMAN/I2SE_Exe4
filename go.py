"""Race run in the simulator: as many laps as possible in 60 s, with the picture arriving late.

  python go.py                          # white board 1, live window
  python go.py pink_s pink --headless   # other boards: board1 board2 pink pink_s yair oval; colors: white pink dark
  python go.py --profile white          # simulate YOUR learned car physics & board map from profiles/white.json
  python go.py --profile white --train 20   # train bidirectional lap-map over 20 digital-twin episodes
"""
import math
import sys
from fpv.sim import Sim
from fpv.track_map import TrackMapDriver, load_map, save_map
from run_sim import run


def _pop_flag(argv, flag, takes_value=False, default=None):
    if flag not in argv:
        return argv, default
    idx = argv.index(flag)
    if takes_value:
        val = argv[idx + 1]
        return argv[:idx] + argv[idx + 2:], val
    return argv[:idx] + argv[idx + 1:], True


if __name__ == "__main__":
    argv = list(sys.argv[1:])
    argv, headless = _pop_flag(argv, "--headless", False, False)
    argv, reverse = _pop_flag(argv, "--reverse", False, False)
    argv, no_map = _pop_flag(argv, "--no-map", False, False)
    argv, reset_map = _pop_flag(argv, "--reset-map", False, False)
    argv, save_map_flag = _pop_flag(argv, "--save-map", False, False)
    argv, max_skip_s = _pop_flag(argv, "--max-skip", True, "1")
    argv, train_s = _pop_flag(argv, "--train", True, None)
    argv, profile = _pop_flag(argv, "--profile", True, None)
    show = not headless
    max_skip = int(max_skip_s)

    if train_s is not None:
        from fpv.trainer import train_board_map
        a = [x for x in argv if not x.startswith("--")]
        name = profile or (a[0] if a else "board2")
        track = None if profile else (a[0] if a else "board2")
        colors = None if profile else (a[1] if len(a) > 1 else "white")
        _, summary = train_board_map(
            name, episodes=int(train_s), track=track, colors=colors,
            reset_map=reset_map, both_dirs=True, verbose=True,
        )
        print({k: v for k, v in summary.items() if k != "history"})
    elif profile:
        from fpv.learner import load_profile
        p = load_profile(profile)
        ms = math.degrees(math.atan(2.0 * Sim.WHEELBASE / float(p["turn_circle"])))
        tmap = None
        if not no_map:
            from fpv.sim import Track
            bm = None if reset_map else load_map(profile)
            if bm is not None:
                tr_name = p.get("track", "board1")
                tr_len = float(Track(tr_name, p.get("colors", "white")).length)
                ratio = tr_len / max(bm.lap_length_cm, 1.0)
                if ratio < 0.65 or ratio > 1.40:
                    print(f"[map:{profile}] note: sim track '{tr_name}' ({tr_len:.0f}cm) differs in scale from saved map ({bm.lap_length_cm:.0f}cm); pass --reset-map to map the sim track")
            tmap = TrackMapDriver(
                board_map=bm, name=profile, delay=float(p["delay"]),
                top_speed=float(p["top_speed"]), turn_circle=float(p["turn_circle"]),
                target_yaw=float(p.get("target_yaw", 36.0)), source="sim",
            )
        r = run(laps=100, max_time=60, show=show, max_skip=max_skip,
                track=p.get("track", "board1"), colors=p.get("colors", "white"),
                delay=float(p["delay"]), assumed_delay=float(p["delay"]),
                top_speed=float(p["top_speed"]), assumed_top_speed=float(p["top_speed"]),
                max_steer=ms, assumed_steer=ms, physics=p.get("physics"),
                reverse=reverse, track_map=tmap,
                max_speed=float(p["max_speed"]), min_speed=float(p["min_speed"]))
        if save_map_flag and tmap is not None and tmap.board_map is not None:
            save_map(tmap.board_map)
        print(r)
    else:
        a = [x for x in argv if not x.startswith("--")]
        track = a[0] if a else "board1"
        colors = a[1] if len(a) > 1 else "white"
        tmap = None
        if not no_map:
            bm = None if reset_map else load_map(track)
            tmap = TrackMapDriver(board_map=bm, name=track, delay=0.3, top_speed=Sim.MAX_SPEED, source="sim")
        r = run(laps=100, max_time=60, show=show, max_speed=70, min_speed=45, delay=0.3, max_skip=max_skip,
                track=track, colors=colors, reverse=reverse, track_map=tmap)
        print(r)
