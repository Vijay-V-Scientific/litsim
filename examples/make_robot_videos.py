"""Website demo videos for LitSim: one per robot type, one shared structure.

Every video is the same honest comparison the examples measure — one randomised
hardware world (seed 0), the SAME robot and task driven twice side by side:

  LEFT   the naive approach    (burn setpoints / gravity feedforward / dead-reckon)
  RIGHT  LitSim closed-loop    (encoder / beacon feedback through the bridge)

A live HUD shows each side's error, green once it is inside tolerance. The arm
video is examples/make_video_hero.py (already on the site); this script makes
the other four, in that exact layout, so they read as one series:

  litsim_go2_s2r.mp4     Unitree Go2  — hold a crouch   (height error, mm)
  litsim_skydio_s2r.mp4  Skydio X2    — hover + gust     (drift from target, cm)
  litsim_g1_s2r.mp4      Unitree G1   — stand            (base drop, mm)
  litsim_nav_s2r.mp4     Rover        — patrol + dock    (top-down map, cm)

The pieces are split by responsibility: videokit (canvas/ffmpeg/HUD), scenelab
(shared side-by-side engine), drivers_* (one per robot), rover_map (the 2D map).
This file only assembles and runs them.

Run:
  cd litsim && MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json PYTHONPATH=. python -u examples/make_robot_videos.py
"""
from __future__ import annotations

from videokit import VID, FPS
from scenelab import run_side_by_side
from robot_drivers import make_go2, make_skydio, make_g1
from rover_map import _record, render_nav


def _target_stride(meta, seconds=9.0):
    return max(1, int(meta["steps"] / (seconds * FPS)))


def main():
    jobs = [("go2", make_go2, "litsim_go2_s2r.mp4"),
            ("skydio", make_skydio, "litsim_skydio_s2r.mp4"),
            ("g1", make_g1, "litsim_g1_s2r.mp4")]
    for name, mk, fn in jobs:
        print(f"[{name}] rendering")
        meta, mo, mc, stride = mk()
        run_side_by_side(meta, VID / fn, mo, mc, _target_stride(meta))

    print("[nav] recording patrol + dock")
    recL = _record("open")
    recR = _record("closed")
    render_nav(recL, recR, VID / "litsim_nav_s2r.mp4")
    print("done")


if __name__ == "__main__":
    main()
