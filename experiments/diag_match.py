"""After two fixes the swing-up still rails, so isolate the one question that
matters: when a plan is EXECUTED, does it follow the trajectory the planner
scored? Make one plan from hanging, replay it three ways, compare final states.
 If replay == planner but Scene.step differs, the live loop is the bug.
 If Scene.step(cold) == planner, the planner's own plan is just not robust."""
import math, sys
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim.core import Scene
from litsim import robots, control
from litsim.planners import SwingupILQR

def off_up(th): return abs(float(((th+math.pi)%(2*math.pi))-math.pi))

env = Scene(robots.LIBRARY["cartpole"], "env")
m = env.model; dt = float(m.opt.timestep); nu = int(m.nu); nv = int(m.nv)
rng = np.random.default_rng(0)
q0 = np.array([0.0, math.pi + rng.uniform(-0.05,0.05)])
v0 = rng.uniform(-0.2,0.2,2)

def cost(x,u,t,terminal):
    e = 1.0 - math.cos(float(x[1])); pen = 1e-4*float(np.sum(u**2))
    return (300*e**2 + 30*float(np.sum(x[2:]**2)) + 20*float(x[0]**2) + pen) if terminal else pen

low = Scene(robots.LIBRARY["cartpole"], "low"); low.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low.model, low.data)
w0 = float(control.modal_frequencies(low.model, low.data)[0])

x0 = np.concatenate([q0, v0])
H = int(8.0/dt)
pl = control.plan_multistart(Scene(robots.LIBRARY["cartpole"], "p"), x0, cost,
                             control.pumping_guesses(nu,H,dt,w0), horizon=H, dt=dt, iters=60)
us = pl["us"]; xs = pl["xs"]
print("PLANNER: cost %.4f final off_up %.4f cart %+.3f" % (pl["cost"], off_up(float(xs[-1][1])), float(xs[-1][0])), flush=True)

# (a) control.replay on a fresh scene
r1 = control.replay(Scene(robots.LIBRARY["cartpole"], "a"), us, x0)
print("REPLAY(control.replay): final off_up %.4f cart %+.3f  max|x[0]| %.2f" %
      (off_up(float(r1[-1][1])), float(r1[-1][0]), np.max(np.abs(r1[:,0]))), flush=True)

# (b) control._step loop, cold
sc = Scene(robots.LIBRARY["cartpole"], "b")
x = x0.copy()
for u in us:
    x = control._step(sc.model, sc.data, x, np.asarray(u,float), dt)
print("STEP(_step cold):       final off_up %.4f cart %+.3f" % (off_up(float(x[1])), float(x[0])), flush=True)

# (c) Scene.step(cold=True)
se = Scene(robots.LIBRARY["cartpole"], "c")
se.data.qpos[:] = q0; se.data.qvel[:] = v0; mujoco.mj_forward(se.model, se.data)
maxcart = 0.0
for u in us:
    se.step(np.asarray(u,float), cold=True)
    maxcart = max(maxcart, abs(float(se.data.qpos[0])))
print("STEP(Scene cold):       final off_up %.4f cart %+.3f  max|cart| %.2f" %
      (off_up(float(se.data.qpos[1])), float(se.data.qpos[0]), maxcart), flush=True)

# (d) Scene.step warm (default) - the current task loop behaviour
sw = Scene(robots.LIBRARY["cartpole"], "d")
sw.data.qpos[:] = q0; sw.data.qvel[:] = v0; mujoco.mj_forward(sw.model, sw.data)
maxw = 0.0
for u in us:
    sw.step(np.asarray(u,float))
    maxw = max(maxw, abs(float(sw.data.qpos[0])))
print("STEP(Scene warm):       final off_up %.4f cart %+.3f  max|cart| %.2f" %
      (off_up(float(sw.data.qpos[1])), float(sw.data.qpos[0]), maxw), flush=True)
print("model timestep = %g, horizon = %d steps = %.1f s" % (dt, H, H*dt), flush=True)
