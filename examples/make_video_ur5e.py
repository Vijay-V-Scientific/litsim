"""A website demo video of a faithful, real popular robot: Universal Robots
UR5e (from Google DeepMind's MuJoCo Menagerie, BSD-3-Clause). Proves LitSim's
render path drives a real, mesh-based industrial arm headlessly (zero GPU).

Run: MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -u examples/make_video_ur5e.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import numpy as np
import mujoco
import mujoco_menagerie as mm
from litsim import video

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "videos"))
os.makedirs(OUT, exist_ok=True)


class Adapter:
    """Expose a raw (model, data) pair with the .steps field video.record wants."""
    def __init__(self, model, data):
        self.model, self.data, self.steps = model, data, 0


def main():
    m = mm.load("universal_robots_ur5e")       # downloads + compiles scene.xml once
    d = mujoco.MjData(m)
    video.apply_display(m)                       # brighter headlight for camera
    mujoco.mj_forward(m, d)
    base = d.qpos.copy()
    phase = np.linspace(0.0, np.pi, m.nq)         # a travelling wave: each joint lags the last

    def actions(t):
        # smooth "wave" across the six joints — visibly articulates the whole arm
        return base + 0.4 * np.sin(1.5 * t + phase)

    r = video.record(Adapter(m, d), actions,
                     out=os.path.join(OUT, "ur5e_wave.mp4"),
                     fps=30, stride=2, max_frames=180,
                     distance=1.3, elevation=-25, azimuth=45)
    print("ur5e:", r)


if __name__ == "__main__":
    main()
