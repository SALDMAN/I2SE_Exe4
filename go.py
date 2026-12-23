import sys
from fpv.run_sim import run
print(run(laps=100, max_time=60, show="--headless" not in sys.argv, out="out"))
