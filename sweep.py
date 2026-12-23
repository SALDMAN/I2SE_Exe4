import sys
from fpv import run_sim
from fpv.controller import Controller
orig = Controller.__init__
for mx, mn, kp, kd in [(100,60,70,20),(100,70,70,20),(100,80,60,25),(100,100,70,20),(100,70,90,30)]:
    def init(self, mx=mx, mn=mn, kp=kp, kd=kd): orig(self, kp=kp, kd=kd, max_speed=mx, min_speed=mn)
    Controller.__init__ = init
    r = run_sim.run(laps=100, max_time=30, record=False)
    print(mx, mn, kp, kd, r['laps'], r['off_track'], round(r['max_lateral_cm'],2), r['time'], flush=True)
