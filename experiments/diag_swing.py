"""Real planner, real timestep. Section D (offline) reaches 0.0106 rad; the
task loop rails the cart. Print, at each replan, the live state next to what
the plan predicts at its own end, so planner-bad and tracker-bad separate.
Earlier this diag was wrong because it hardcoded dt=0.005 while the model
steps at 0.002 (core.py) - here dt comes from the model."""
import math, sys, time
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim.core import Scene
from litsim import robots, control
from litsim.planners import SwingupILQR

def off_up(th): return abs(float(((th+math.pi)%(2*math.pi))-math.pi))

def run(seed):
    env_scene = Scene(robots.LIBRARY["cartpole"], "live"); d = env_scene.data
    dt = float(env_scene.model.opt.timestep)
    rng = np.random.default_rng(seed)
    d.qpos[:] = [0.0, math.pi + rng.uniform(-0.05,0.05)]
    d.qvel[:] = rng.uniform(-0.2,0.2,2)
    mujoco.mj_forward(env_scene.model, d)
    ctrl = SwingupILQR(replan=1.0)
    class T:  # minimal shim: the planner wants task.scene/.robot/.t
        robot = "cartpole"; t = 0.0
    sh = T()
    class S: pass
    sh.scene = env_scene
    sh.t = 0.0
    # need a fake task for lqr setup: give it .robot and .scene
    t0 = time.perf_counter()
    for step in range(int(8.0/dt)):
        sh.t = step*dt
        u = ctrl(sh)
        live_off = off_up(float(d.qpos[1]))
        if getattr(ctrl, "_last_replan_step", -1) != step:
            pass
        prev_plan_id = id(ctrl.plan)
        env_scene.step(u, cold=True)
        # detect replan by the planner bumping t_plan
        if abs(sh.t - ctrl.t_plan) < dt and step > 0:
            print("t=%.2f LIVE off=%.3f cart=%+.2f | PLAN cost=%.4f pred_off=%.3f"
                  % (sh.t, live_off, float(d.qpos[0]),
                     getattr(ctrl,'last_cost',float('nan')),
                     getattr(ctrl,'last_pred_off',float('nan'))), flush=True)
        if abs(float(d.qpos[0])) > 1.85:
            print("RAIL t=%.2f cart=%+.2f off=%.3f" % (sh.t, float(d.qpos[0]), off_up(float(d.qpos[1]))), flush=True)
            break
    print("final off_up=%.3f cart=%+.2f  wall %.1f s" % (off_up(float(d.qpos[1])), float(d.qpos[0]), time.perf_counter()-t0), flush=True)

run(0)
