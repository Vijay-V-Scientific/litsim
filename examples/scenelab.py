"""Shared 3D side-by-side machinery for the LitSim demo series (mirrors
examples/make_video_hero.py). Given two side-factories, it steps both real
controllers, renders each panel, paints the HUD/footer and pipes frames to an
MP4 — the same honest open-vs-closed comparison every video in the series uses."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

# videokit first: it sets MUJOCO_GL=egl before mujoco is imported, so the
# headless EGL backend is selected. Keep this import above `import mujoco`.
from videokit import Writer, hud, footer, PW, PH, GAP, HEADER, CW, CH, BGC, FPS
import mujoco


def panel(rend, data, cam):
    rend.update_scene(data, camera=cam)
    return Image.fromarray(rend.render())


def fit_cam(model, elev=-14.0, azim=35.0, margin=1.15, pad=0.0, track=None):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    lo = np.array([1e9, 1e9, 1e9])
    hi = np.array([-1e9, -1e9, -1e9])
    for g in range(model.ngeom):
        p, s = d.geom_xpos[g], model.geom_size[g]
        lo = np.minimum(lo, p - s)
        hi = np.maximum(hi, p + s)
    lo -= pad                       # leave room for motion below the keyframe
    hi += pad
    c = mujoco.MjvCamera()
    if track is not None:
        # follow the base body so a drifting/crouching robot is never cropped
        c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        c.trackbodyid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, track)
        c.lookat[:] = (lo + hi) / 2   # initial; MuJoCo recentres on the body
        c.distance = float(np.linalg.norm(hi - lo)) * margin
    else:
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.trackbodyid = -1
        c.lookat[:] = (lo + hi) / 2
        c.distance = float(np.linalg.norm(hi - lo)) * margin
    c.elevation, c.azimuth = elev, azim
    return c


def sky_cam():
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.trackbodyid = -1
    c.lookat[:] = [0.4, 0.0, 0.55]
    c.distance = 4.6
    c.elevation, c.azimuth = -12.0, 135.0   # look toward the +x gust direction
    return c


class Side:
    """One panel: a scene, its open bridge, a tick() that steps the real
    controller once, err() in display units, and close()."""
    def __init__(self, scene, cam):
        self.scene, self.cam = scene, cam
        self.data = scene.data


def run_side_by_side(meta, out, make_open, make_closed, stride, final_beat=1.0):
    L = make_open()
    R = make_closed()
    rendL = mujoco.Renderer(L.scene.model, height=PH, width=PW)
    rendR = mujoco.Renderer(R.scene.model, height=PH, width=PW)
    steps = meta["steps"]
    w = Writer(out)
    canvas = Image.new("RGB", (CW, CH), BGC)
    dr = ImageDraw.Draw(canvas)

    def frame():
        canvas.paste(panel(rendL, L.data, L.cam), (GAP, HEADER))
        canvas.paste(panel(rendR, R.data, R.cam), (GAP + PW + GAP, HEADER))
        eL, eR = L.err(), R.err()
        hud(dr, meta, eL, eR, eL <= meta["tolL"], eR <= meta["tolR"])
        footer(dr, meta, eL, eR)
        w.emit(canvas)

    try:
        for k in range(steps):
            L.tick(); R.tick()
            if k % stride == 0:
                frame()
        for _ in range(int(final_beat * FPS)):
            frame()
    finally:
        L.close(); R.close(); w.close()
