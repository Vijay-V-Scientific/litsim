"""LitSim website video (Franka Panda): the same Panda, two controllers.

Identical pipeline to make_video_hero.py (UR5e), proving the hero result is not
specific to one arm. One randomised Franka Panda hardware world (seed 0) is
driven twice in lock-step:

  LEFT   open-loop          — burn the joint setpoints in; heavy real links,
                              gravity, motor lag and noise mean it misses.
  RIGHT  LitSim closed-loop — read the (noisy, delayed) encoders, FK the ACTUAL
                              hand on the known nominal geometry, bias to close
                              the gap. Uses a body-based Jacobian (the Panda has
                              no tool site), the same PD+integral controller.

Run:
    cd litsim && MUJOCO_GL=egl PYTHONPATH=. python -u examples/make_video_franka.py
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import subprocess
import sys
from pathlib import Path

import numpy as np
import mujoco
import mujoco_menagerie as mm
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from franka_pick_place_s2r import (              # noqa: E402  reuse, don't reinvent
    design, PandaScene, Controller, MODEL, HAND, REACH_TOL, SETTLE_SECONDS)
from litsim import video                        # noqa: E402
from litsim.domain import Randomizer            # noqa: E402
from litsim.hardware import LoopbackBridge       # noqa: E402

OUT = HERE.parent / "videos" / "litsim_franka_s2r.mp4"
OUT.parent.mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PW, PH = 600, 450
GAP, HEADER, FOOTER = 12, 116, 40
CW, CH = 2 * PW + 3 * GAP, HEADER + PH + FOOTER + GAP
FPS = 24
SEED = 0

RAND = Randomizer(mass=(0.7, 1.3), damping=(0.4, 2.5),
                  gain=(0.7, 1.3), timestep=(0.8, 1.2), frictionloss=0.4)

GREEN, RED, WHITE, SUBTLE = (120, 255, 150), (255, 110, 110), (235, 240, 250), (150, 165, 190)


def font(sz):
    return ImageFont.truetype(FONT, sz)


def build_world(closed, nominal, targets, cartesian):
    scene = PandaScene(mm.load(MODEL))
    video.apply_display(scene.model)
    rng = np.random.default_rng(SEED)
    RAND.sample(scene.model, rng)
    eff = RAND.sample_effects(rng)
    br = LoopbackBridge(scene, eff)
    br.__enter__()
    ctrl = Controller(nominal, targets, cartesian, closed)
    return scene, br, ctrl


def make_camera(nominal):
    d = mujoco.MjData(nominal)
    mujoco.mj_forward(nominal, d)
    centre, dist = video.autoframe(nominal, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.trackbodyid = -1
    cam.lookat[:] = centre
    cam.distance = dist * 0.62
    cam.elevation, cam.azimuth = -18.0, 45.0
    return cam


def panel(rend, data, cam):
    rend.update_scene(data, camera=cam)
    return Image.fromarray(rend.render())


def hud(dr, err_l, err_r):
    dr.rectangle([0, 0, CW, HEADER], fill=(10, 14, 24))
    dr.text((CW // 2, 10), "LitSim sim-to-real — the same Franka Panda, two controllers",
            font=font(23), fill=WHITE, anchor="ma")
    dr.text((CW // 2, 40), "heavier real links, motor lag, noisy delayed encoders  "
            "·  green = landed inside 20 mm", font=font(15), fill=SUBTLE, anchor="ma")
    for x, label, err in ((GAP, "OPEN-LOOP  ·  burn the setpoints", err_l),
                          (GAP + PW + GAP, "LITSIM CLOSED-LOOP  ·  encoder feedback", err_r)):
        ok = err <= REACH_TOL * 1000
        dr.text((x, 58), label, font=font(17), fill=SUBTLE)
        dr.text((x, 84), f"hand error   {err:6.1f} mm", font=font(21),
                fill=GREEN if ok else RED)


def footer(dr, err_l, err_c):
    dr.rectangle([0, HEADER + PH, CW, CH], fill=(10, 14, 24))
    dr.text((CW // 2, HEADER + PH + 10),
            f"Same hardware, unseen at design time: open-loop misses by "
            f"{err_l:.0f} mm, LitSim closed-loop lands within {err_c:.1f} mm.",
            font=font(17), fill=WHITE, anchor="ma")


def main():
    nominal, targets, cartesian = design()
    print("design: ", len(targets), "waypoints; camera fitted to nominal Panda")

    s_o, b_o, c_o = build_world(False, nominal, targets, cartesian)
    s_c, b_c, c_c = build_world(True, nominal, targets, cartesian)
    cam = make_camera(nominal)
    rend_o = mujoco.Renderer(s_o.model, height=PH, width=PW)
    rend_c = mujoco.Renderer(s_c.model, height=PH, width=PW)

    dt = float(s_o.model.opt.timestep)
    settle = int(SETTLE_SECONDS / dt)
    STRIDE = 8
    PIXEL_MOVE = 0.5
    LANDING_BEAT = 5
    slowmo = (1.0 / (dt * FPS)) / STRIDE
    print(f"dt={dt:.4f}s  stride={STRIDE} (~{slowmo:.1f}x slow-mo, panel-diff gated)  "
          f"settle cap={settle} steps/waypoint")

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
         "-s", f"{CW}x{CH}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-", "-an",
         "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(OUT)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    canvas = Image.new("RGB", (CW, CH), (10, 14, 24))
    err_l = err_c = 0.0
    frames = 0
    prev_panel = None
    try:
        for i in range(len(targets)):
            c_o.reset(dt); c_c.reset(dt)
            has_motion = False
            unchanged = 0
            for k in range(settle):
                for br, ctrl in ((b_o, c_o), (b_c, c_c)):
                    q, v = br.read_state()
                    br.send_command(ctrl.command(i, q, v))
                    br.step()
                if k % STRIDE:
                    continue
                pa_img = panel(rend_o, s_o.data, cam)
                pc_img = panel(rend_c, s_c.data, cam)
                panels = np.concatenate(
                    [np.asarray(pa_img, np.int16), np.asarray(pc_img, np.int16)], axis=1)
                changed = prev_panel is None or \
                    float(np.abs(panels - prev_panel).mean()) > PIXEL_MOVE
                prev_panel = panels
                if changed:
                    unchanged, has_motion = 0, True
                else:
                    unchanged += 1
                emit = changed or (has_motion and unchanged <= LANDING_BEAT)
                if emit:
                    err_l = float(np.linalg.norm(s_o.site_pos(HAND) - cartesian[i])) * 1000
                    err_c = float(np.linalg.norm(s_c.site_pos(HAND) - cartesian[i])) * 1000
                    canvas.paste(pa_img, (GAP, HEADER))
                    canvas.paste(pc_img, (GAP + PW + GAP, HEADER))
                    _dr = ImageDraw.Draw(canvas)
                    hud(_dr, err_l, err_c); footer(_dr, err_l, err_c)
                    ffmpeg.stdin.write(np.asarray(canvas).tobytes())
                    frames += 1
            err_l = float(np.linalg.norm(s_o.site_pos(HAND) - cartesian[i])) * 1000
            err_c = float(np.linalg.norm(s_c.site_pos(HAND) - cartesian[i])) * 1000
        for _ in range(int(0.8 * FPS)):
            canvas.paste(panel(rend_o, s_o.data, cam), (GAP, HEADER))
            canvas.paste(panel(rend_c, s_c.data, cam), (GAP + PW + GAP, HEADER))
            _dr = ImageDraw.Draw(canvas)
            hud(_dr, err_l, err_c); footer(_dr, err_l, err_c)
            ffmpeg.stdin.write(np.asarray(canvas).tobytes())
            frames += 1
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        for b in (b_o, b_c):
            b.__exit__(None, None, None)

    if ffmpeg.returncode != 0:
        raise RuntimeError("ffmpeg: " + ffmpeg.stderr.read().decode()[:300])
    print(f"FINAL  open-loop {err_l:.1f} mm  closed-loop {err_c:.1f} mm")
    print(f"{frames} frames @ {FPS}fps = {frames/FPS:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
