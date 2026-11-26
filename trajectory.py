"""Ground-truth trajectory (not pixels): distance-to-target over the whole
first waypoint, for kd=0 / 0.1 / 0.2, to see the oscillation shape and pick
the damping that makes the arm glide instead of bounce."""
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

def traj(gain, kd):
    nominal, targets, cartesian = s2r.design()
    scene = UR5eScene(mm.load(MODEL)); video.apply_display(scene.model)
    rng = np.random.default_rng(SEED)
    RAND.sample(scene.model, rng); eff = RAND.sample_effects(rng)
    br = LoopbackBridge(scene, eff); br.__enter__()
    ctrl = Controller(nominal, targets, cartesian, closed=True, gain=gain, kd=kd)
    dt = scene.model.opt.timestep
    ctrl.reset(dt)
    dists = []
    for _ in range(int(1.2 / dt)):          # full settle, plenty
        q, v = br.read_state()
        br.send_command(ctrl.command(0, q, v)); br.step()
        dists.append(float(np.linalg.norm(scene.site_pos(EE) - cartesian[0])) * 1000)
    br.__exit__(None, None, None)
    return np.array(dists)

for kd in (0.0, 0.1, 0.2, 0.4):
    d = traj(6.0, kd)
    # count sign reversals in the distance = oscillation crossings of the target
    dd = np.diff(d)
    rev = int(np.sum(np.abs(dd[1:]) > 0.05) and np.count_nonzero(dd[1:] * dd[:-1] < 0))
    # sample ~26 points to print the shape
    s = d[::max(1, len(d)//26)]
    print(f"kd={kd}: final={d[-1]:.2f}mm  min={d.min():.2f}  max={d.max():.2f}  "
          f"reversals={rev}")
    print("   ", " ".join(f"{x:5.1f}" for x in s))
