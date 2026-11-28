"""Base layer for the LitSim demo-video series: canvas geometry, fonts, the
ffmpeg writer and the HUD text that every video in the series shares.

Import this module FIRST in any video script: it sets the headless EGL backend
before `mujoco` initialises, and puts `litsim/` and `litsim/examples/` on
sys.path so the per-robot example controllers (go2_balance_s2r, ...) import by
plain name. Everything here is pure drawing / process plumbing — no MuJoCo, no
scene — so it can be tested without a simulation."""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VID = HERE.parent / "videos"
VID.mkdir(parents=True, exist_ok=True)
POST = HERE.parent.parent / "vijay-website" / "assets"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

PW, PH = 600, 450
GAP, HEADER, FOOTER = 12, 116, 44
CW, CH = 2 * PW + 3 * GAP, HEADER + PH + FOOTER + GAP
FPS = 30
BGC = (10, 14, 24)
GREEN, RED, WHITE, SUBTLE = (120, 255, 150), (255, 110, 110), (235, 240, 250), (150, 165, 190)
CYAN = (110, 220, 235)


def font(sz, bold=True):
    return ImageFont.truetype(FONT if bold else FONT_R, sz)


class Writer:
    """ffmpeg rawvideo pipe at CWxCH; remembers the last frame as a poster."""
    def __init__(self, out):
        self.out = out
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec",
             "rawvideo", "-s", f"{CW}x{CH}", "-pix_fmt", "rgb24", "-r", str(FPS),
             "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "20", "-preset", "medium", str(out)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.frames = 0
        self.last = None

    def emit(self, canvas):
        b = np.asarray(canvas).tobytes()
        self.ffmpeg.stdin.write(b)
        self.frames += 1
        self.last = canvas.copy()

    def close(self):
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        if self.ffmpeg.returncode != 0:
            raise RuntimeError("ffmpeg: " + self.ffmpeg.stderr.read().decode()[:300])
        if self.last is not None:
            self.last.save(str(POST / (Path(self.out).stem + "-poster.jpg")),
                           quality=86)
        print(f"  {self.frames} frames @ {FPS}fps = {self.frames/FPS:.1f}s -> {self.out}")


def hud(dr, meta, errL, errR, okL, okR):
    dr.rectangle([0, 0, CW, HEADER], fill=BGC)
    dr.text((CW // 2, 12), meta["title"], font=font(24), fill=WHITE, anchor="ma")
    dr.text((CW // 2, 42), meta["sub"], font=font(15), fill=SUBTLE, anchor="ma")
    for x, label, err, ok in ((GAP, meta["lL"], errL, okL),
                              (GAP + PW + GAP, meta["lR"], errR, okR)):
        dr.text((x, 60), label, font=font(17), fill=SUBTLE)
        dr.text((x, 86), f"{meta['metric']}   {meta['fmt'](err)}",
                font=font(21), fill=GREEN if ok else RED)


def footer(dr, meta, errL, errR):
    dr.rectangle([0, HEADER + PH, CW, CH], fill=BGC)
    dr.text((CW // 2, HEADER + PH + 12), meta["foot"].format(meta["fmt"](errL),
 meta["fmt"](errR)),
            font=font(17), fill=WHITE, anchor="ma")
