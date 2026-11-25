"""Render website demo videos for LitSim — headless, no free GPU needed.

Run:  MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -u examples/make_videos.py
Forces the CPU renderer so it works next to TLP; see litsim/video.py.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import numpy as np
from litsim import core, video

OUT = os.path.join(os.path.dirname(__file__), "..", "videos")
os.makedirs(OUT, exist_ok=True)


def cartpole_swingup():
    """Energy-pumping swing-up then LQR balance. The classic under-actuated
    demo: pump the pole up on the energy of the cart, catch it upright."""
    xml = video.add_lighting(core.CARTPOLE)
    s = core.Scene(xml, "cartpole")
    dt = s.model.opt.timestep
    target_energy = 9.81 * 0.6          # m*g*h at upright (pole 0.6 m, ~1 kg)
    total = int(8.0 / dt)               # 8 s of sim

    def actions(t):
        q = s.joint_positions(); v = s.joint_velocities()
        x, th = q[0], q[1]; vx, w = v[0], v[1]
        E = 0.5 * (vx**2) + 9.81 * (np.cos(th) - 1.0)   # rel to hanging
        cos_th = np.cos(th)
        if cos_th > 0.98 and abs(th) < 0.2:             # near upright -> balance
            return np.array([-12.0 * x - 8.0 * vx + 3.0 * th + 2.5 * w])
        # pump: push the cart in the direction that adds energy
        u = np.sign(w * np.cos(th)) * 0.85
        if abs(x) > 0.5:                                 # stay on the rail
            u = np.sign(-x) * 0.6
        return np.array([float(u)])

    r = video.record(s, actions, out=os.path.join(OUT, "cartpole_swingup.mp4"),
                     fps=30, stride=int(1/60/dt*4), distance=1.9, elevation=-14,
                     azimuth=0, max_frames=240, track_body="cart")
    # upright at the end?
    s.step(n=1)
    print("cartpole:", r, "final cos(theta)=%.3f" % np.cos(s.joint_positions()[1]))


def arm_reach():
    """A pick-and-place shape: the arm visits a small sequence of reachable
    waypoints through its own position actuators — shows the workspace and
    smooth multi-joint motion."""
    s = core.Scene(video.add_lighting(core.ARM), "arm")
    WAY = np.array([[0.0, 0.3, 0.3], [0.9, 0.6, -0.4], [-0.9, 0.8, -0.5],
                    [0.0, 0.4, 0.5], [0.0, 0.3, 0.3]])
    dt = s.model.opt.timestep
    seg = int(1.6 / dt)
    total = (len(WAY) - 1) * seg

    def actions(t):
        step = int(t / (seg * dt))
        f = (t % (seg * dt)) / (seg * dt)
        step = min(step, len(WAY) - 2)
        return (1 - f) * WAY[step] + f * WAY[step + 1]

    r = video.record(s, actions, out=os.path.join(OUT, "arm_reach.mp4"),
                     fps=30, stride=int(1/60/dt*2), distance=1.25, elevation=-24,
                     azimuth=55, max_frames=260, track_body="base")
    print("arm:", r, "ee at", np.round(s.site_pos("ee"), 3))


if __name__ == "__main__":
    cartpole_swingup()
    arm_reach()
    print("videos in", os.path.abspath(OUT))
