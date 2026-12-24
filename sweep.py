"""Try controller settings in the simulator and print laps / lane departure for each."""
from run_sim import run

if __name__ == "__main__":
    for mx, mn, kp, kd in [(100, 60, 70, 20), (100, 70, 70, 20), (100, 80, 60, 25), (100, 100, 70, 20), (100, 70, 90, 30)]:
        r = run(laps=100, max_time=30, record=False, max_speed=mx, min_speed=mn, kp=kp, kd=kd)
        print(mx, mn, kp, kd, r["laps"], r["off_track"], round(r["max_lateral_cm"], 2), r["time"], flush=True)
