"""Is the arm's *joint configuration* smooth at the rate the video samples
(1 frame per STRIDE steps)? Distance-to-target can hide an elbow that flaps.
Log the joints the eye watches (shoulder_lift, elbow, wrist_1) at stride 8
across the first transit and report the per-written-frame change."""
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
SEED = 0; STRIDE = 8
WATCH = ["shoulder_lift_joint", "elbow_joint", "wrist_1_joint"]

def run(kd):
    nominal, targets, cartesian = s2r.design()
    scene = UR5eScene(mm.load(MODEL)); video.apply_display(scene.model)
    rng = np.random.default_rng(SEED)
    RAND.sample(scene.model, rng); eff = RAND.sample_effects(rng)
    br = LoopbackBridge(scene, eff); br.__enter__()
    ctrl = Controller(nominal, targets, cartesian, closed=True, gain=6.0, kd=kd)
    dt = scene.model.opt.timestep
    ctrl.reset(dt)
    m = scene.model
    adr = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, qn)])
           for qn in WATCH]
    rows = []
    for s in range(int(1.2 / dt)):
        q, v = br.read_state()
        br.send_command(ctrl.command(0, q, v)); br.step()
        if s % STRIDE == 0:
            d = br.scene.data
            rows.append([float(np.degrees(d.qpos[a])) for a in adr])
    br.__exit__(None, None, None)
    return np.array(rows)

import mujoco as mj
ADRS = None
for kd in (0.0, 0.2):
    r = run(kd)
    step = np.diff(r, axis=0)
    print(f"\nkd={kd}: elbow (deg) at each WRITTEN frame:")
    print("   ", " ".join(f"{x:6.1f}" for x in r[:,1]))
    print(f"   per-frame change (deg):")
    print("   ", " ".join(f"{x:6.2f}" for x in step[:,1]))
    # reversals of direction in the elbow = visible flap
    rev = int(np.count_nonzero(step[1:,1] * step[:-1,1] < 0))
    mx = float(np.max(np.abs(step[:,1])))
    print(f"   elbow reversals={rev}  max per-frame elbow step={mx:.2f} deg")
