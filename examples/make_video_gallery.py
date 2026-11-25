"""Render a 'calibration wave' demo video for any robot LitSim can load.

LitSim's own little robots (cartpole, arm) are shown by make_videos.py. This
script is for the FAITHFUL real-robot models (Google DeepMind's MuJoCo
Menagerie) that prove the LitSim engine drives robots people actually buy:

    MUJOCO_GL=egl PYTHONPATH=. python -u examples/make_video_gallery.py \\
        universal_robots_ur5e franka_emika_panda boston_dynamics_spot

The motion is a gentle travelling wave across only the ACTUATED joints (looked
up through each actuator's joint -> qpos address), so robots on a free base
(a quadruped, a biped) are not disturbed in their floating root pose. Small
amplitude: a wave, not a dance. Good for a website 'we simulate this robot'
tile.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import sys
import numpy as np
import mujoco
import mujoco_menagerie as mm
from litsim import video

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "videos"))
os.makedirs(OUT, exist_ok=True)


class Adapter:
    def __init__(self, model, data):
        self.model, self.data, self.steps = model, data, 0


def actuated_qpos_addrs(model):
    """qpos address of the (hinge/slide) joint each actuator drives. A Menagerie
    robot on a free base has a 7-wide root quaternion at the start of qpos that
    we must NOT perturb — so we wave only these addresses."""
    addrs = []
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i, 0])
        if jid >= 0:
            addrs.append(int(model.jnt_qposadr[jid]))
    return np.array(addrs, int)


def render(name, *, seconds=5.0, amp=0.16, dist=1.3, elev=-25, azim=45, fps=30, stride=2):
    m = mm.load(name)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    video.apply_display(m)
    base = d.qpos.copy()
    addrs = actuated_qpos_addrs(m)
    n = len(addrs)
    phase = np.linspace(0.0, np.pi, n) if n else np.zeros(0)
    ctr = {"k": 0}

    def actions(t):
        # Drive the wave by a call counter, not sim-time: Menagerie models use
        # different physics timesteps, so a per-step phase makes the clip move
        # at the same visible speed regardless of dt.
        ctr["k"] += 1
        ctrl = np.zeros(m.nu)
        ctrl[:] = base[addrs] + amp * np.sin(0.06 * ctr["k"] + phase)
        return ctrl

    # Auto-frame fits the camera to whatever robot this is, so one renderer
    # covers the whole catalogue — no hand-tuned per-robot camera.
    r = video.record(Adapter(m, d), actions,
                     out=os.path.join(OUT, f"{name}.mp4"),
                     fps=fps, stride=stride, max_frames=int(seconds * fps / stride),
                     auto_frame=True, elevation=elev, azimuth=azim)
    print(f"  {name}: {r['frames']} frames {r['seconds']}s -> {os.path.basename(r['out'])}", flush=True)
    return r


if __name__ == "__main__":
    names = sys.argv[1:] or ["franka_emika_panda", "boston_dynamics_spot"]
    for nm in names:
        try:
            render(nm)
        except Exception as e:
            print(f"  {nm}: FAILED {type(e).__name__}: {str(e)[:80]}", flush=True)
