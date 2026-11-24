"""Global cart penalty punishes using the track; the rail is only at +-1.8.
Try a one-sided soft barrier: zero inside +-margin, quadratic outside. The
planner may roam the whole 1 m of track free, but a plan that reaches the end
pays hard - which is what the task's termination does."""
import math, sys
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim.core import Scene
from litsim import robots, control

def off_up(th): return abs(float(((th+math.pi)%(2*math.pi))-math.pi))
dt = float(Scene(robots.LIBRARY["cartpole"], "t").model.opt.timestep)
low = Scene(robots.LIBRARY["cartpole"], "low"); low.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low.model, low.data)
w0 = float(control.modal_frequencies(low.model, low.data)[0]); nu = 1
H = int(5.0/dt)
RAIL, MARGIN = 1.8, 1.1

def barrier(c):
    a = abs(c) - MARGIN
    return a*a if a > 0 else 0.0

for kw in (200.0, 800.0, 3000.0):
    wins = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        q0 = np.array([0.0, math.pi + rng.uniform(-0.05,0.05)]); v0 = rng.uniform(-0.2,0.2,2)
        x0 = np.concatenate([q0, v0])
        def cost(x, u, t, terminal):
            e = 1.0 - math.cos(float(x[1])); pen = 1e-4*float(np.sum(u**2)) + kw*barrier(float(x[0]))
            if terminal:
                return 300*e**2 + 30*float(np.sum(x[2:]**2)) + 20*float(x[0]**2) + pen
            return pen
        r = control.plan_multistart(Scene(robots.LIBRARY["cartpole"], "p"), x0, cost,
 control.pumping_guesses(nu,H,dt,w0), horizon=H, dt=dt, iters=60)
        xs = control.replay(Scene(robots.LIBRARY["cartpole"], "r"), r["us"], x0)
        ok = off_up(float(xs[-1][1])) < 0.35 and np.max(np.abs(xs[:,0])) < RAIL
        wins += ok
    print("kw=%6.0f  %d/5 plans upright-and-inside-rail" % (kw, wins), flush=True)
