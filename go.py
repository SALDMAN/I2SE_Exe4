"""Race run in the simulator: as many laps as possible in 60 s, with the picture arriving 0.3 s late.

  python go.py                          # white board 1, live window
  python go.py pink pink --headless     # other boards: board1 board2 pink yair oval; colors: white pink dark
"""
import sys
from run_sim import run

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    print(run(laps=100, max_time=60, show="--headless" not in sys.argv, max_speed=70, min_speed=45, delay=0.3,
              track=a[0] if a else "board1", colors=a[1] if len(a) > 1 else "white"))
