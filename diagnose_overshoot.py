"""Tune the closed-loop PD controller: scan gain x kd, report overshoot,
commanded-setpoint jitter (the 'shake'), and landing accuracy for every
waypoint — on the exact seed-0 randomised UR5e world the hero video uses.

Goal: minimise overshoot + jitter WITHOUT letting landing accuracy regress
(the site promises <=3.2mm worst-case). A good cell is near-zero overshoot,
low jitter, and all waypoints well inside the 20mm tolerance.
"""
import os, importlib.util
import numpy as np
path = os.path.join(os.path.dirname(__file__), "examples", "ur5e_pick_place_s2r.py")
spec = importlib.util.spec_from_file_location("s2r", path)
s2r = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2r)
import mujoco_menagerie as mm
from litsim.domain import Randomizer
from litsim.hardware import LoopbackBridge
from litsim import video
UR5eScene, Controller, MODEL, EE = s2r.UR5eScene, s2r.Controller, s2r.MODEL, s2r.EE
RAND = Randomizer(mass=(0.7, 1.3), damping=(0.4, 2.5), gain=(0.7, 1.3),
                  timestep=(0.8, 1.2), frictionloss=0.4)
SEED = 0
TOL = 20.0          # the tolerance the website claims


def make():
    nominal, targets, cartesian = s2r.design()
    scene = UR5eScene(mm.load(MODEL))
    video.apply_display(scene.model)
    rng = np.random.default_rng(SEED)
    RAND.sample(scene.model, rng); eff = RAND.sample_effects(rng)
    br = LoopbackBridge(scene, eff); br.__enter__()
    return nominal, targets, cartesian, scene, br


def evaluate(gain, kd, label=""):
    nominal, targets, cartesian, scene, br = make()
    ctrl = Controller(nominal, targets, cartesian, closed=True, gain=gain, kd=kd)
    dt = scene.model.opt.timestep
    settle = int(0.9 / dt)
    landing = []
    overshoot_mm = 0.0; jitter_deg = 0.0
    for i in range(len(targets)):
        ctrl.reset(dt)
        dists = []; prev = None
        for _ in range(settle):
            q, v = br.read_state()
            u = ctrl.command(i, q, v)
            if prev is not None:
                jitter_deg = max(jitter_deg, np.degrees(np.max(np.abs(u - prev))))
            prev = u
            br.send_command(u); br.step()
            dists.append(float(np.linalg.norm(scene.site_pos(EE) - cartesian[i])))
        final = float(np.mean(dists[-200:])) * 1000
        # overshoot = how far past target (below its resting distance) it dipped
        overshoot_mm = max(overshoot_mm, final - min(dists) * 1000)
        landing.append(final)
    br.__exit__(None, None, None)
    worst = max(landing)
    flag = "OK " if worst <= TOL else "FAIL"
    print(f"{label:>22} gain={gain:>3} kd={kd:<4}: "
          f"overshoot={overshoot_mm:6.2f}mm  jitter={jitter_deg:6.3f}deg  "
          f"landings={[round(x,1) for x in landing]}  worst={worst:6.2f}mm  {flag}")
    return overshoot_mm, jitter_deg, worst


print("baseline (current controller = proportional only, kd=0):")
evaluate(6.0, 0.0, "current")
print("\nscan kd at the current gain (add velocity damping):")
for kd in (0.02, 0.05, 0.10, 0.20):
    evaluate(6.0, kd, f"")
print("\nlower gain + moderate damping (the gentler regime):")
for g, kd in ((3.0, 0.05), (3.0, 0.10), (2.0, 0.10), (1.5, 0.10)):
    evaluate(g, kd, f"")
