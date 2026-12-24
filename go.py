"""Race run in the simulator: as many laps as possible in 60 s."""
import sys
from run_sim import run

if __name__ == "__main__":
    print(run(laps=100, max_time=60, show="--headless" not in sys.argv, max_speed=100, min_speed=95))
