"""The winning plan ends correctly but swings the cart to 3.21 m; the task rail
is 1.80 m, so it dies at t=1.6 s. Does adding a running penalty on cart
excursion (the honest cost of a railled cart) yield a plan that both succeeds
and stays inside the rail? Scan a few weights, replay each, report the max
cart excursion - which is the number the task's own termination checks."""
import math, sys
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim.core import Scene
from litsim import robots, control

def off_up(th): return abs(float(((th+math.pi)%(2*math.pi))-math.pi))
dt = float(Scene(robots.LIBRARY["cartpole"], "t").model.opt.timestep)
rng = np.random.default_rng(0)
q0 = np.array([0.0, math.pi + rng.uniform(-0.05,0.05)]); v0 = rng.uniform(-0.2,0.2,2)
x0 = np.concatenate([q0, v0])
low = Scene(robots.LIBRARY["cartpole"], "low"); low.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low.model, low.data)
w0 = float(control.modal_frequencies(low.model, low.data)[0]); nu = 1
H = int(8.0/dt)

print("  %-7s %9s %9s %9s %10s" % ("wx", "cost", "final off", "final cart", "max|cart|"), flush=True)
for wx in (0.0, 5.0, 20.0, 60.0, 150.0, 400.0):
    def cost(x, u, t, terminal):
        e = 1.0 - math.cos(float(x[1])); pen = 1e-4*float(np.sum(u**2))
        c = wx*float(x[0]**2)                      # running: the rail is real
        if terminal:
            return 300*e**2 + 30*float(np.sum(x[2:]**2)) + 20*float(x[0]**2) + c + pen
        return c + pen
    r = control.plan_multistart(Scene(robots.LIBRARY["cartpole"], "p"), x0, cost,
                                control.pumping_guesses(nu,H,dt,w0), horizon=H, dt=dt, iters=60)
    xs = control.replay(Scene(robots.LIBRARY["cartpole"], "r"), r["us"], x0)
    print("  %-7.0f %9.4f %9.4f %9.3f %10.2f" %
          (wx, r["cost"], off_up(float(xs[-1][1])), float(xs[-1][0]),
           np.max(np.abs(xs[:,0]))), flush=True)
