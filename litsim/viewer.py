"""Browser front-end for LitSim: viser streams MuJoCo poses to a normal web
browser — no GPU, no Qt, no OpenGL on the viewing machine. TLP can drive it
headlessly and screenshot it."""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import mujoco
import viser

from .core import Scene

# MuJoCo builds capsules and cylinders along its local Y axis; viser builds
# them along Z. This 90 degree rotation about X maps one onto the other.
_Y_UP_TO_Z_UP = (0.7071067811865476, 0.7071067811865476, 0.0, 0.0)  # wxyz


def _rgb(color) -> tuple:
    """MuJoCo float rgba -> viser uint8 rgb."""
    return (int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        return (0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S,
                (R[1, 0] - R[0, 1]) / S)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S,
                (R[0, 2] + R[2, 0]) / S)
    if R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S,
                (R[1, 2] + R[2, 1]) / S)
    S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S,
            (R[1, 2] + R[2, 1]) / S, 0.25 * S)


def _quat_mul_wxyz(a: tuple, b: tuple) -> tuple:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


class Viewer:
    """Show a Scene in a browser at http://localhost:<port>.

    start() runs physics + streaming in a background thread; step_once()
    does one frame so TLP can drive the viewer itself, no thread needed.
    """

    def __init__(self, scene: Scene, port: int = 8080, fps: float = 60.0):
        self.scene = scene
        self.model = scene.model
        self.fps = fps
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.url = f"http://localhost:{port}"

        self.running = True
        self._handles: list = []
        self._sliders: list = []
        self._ranges: list = []

        self._build_geometry()
        self._build_gui()

        self._thread = None
        self._stop = threading.Event()
        self.frames = 0

    # ---------- geometry: MuJoCo primitives -> viser shapes ----------
    def _build_geometry(self):
        m, d = self.model, self.scene.data
        self.server.scene.add_grid("/world/floor", width=4, height=4, plane="xy")
        for g in range(m.ngeom):
            gtype = int(m.geom_type[g])
            rgba = m.geom_rgba[g]
            color, opacity = _rgb(rgba), float(rgba[3])
            size = m.geom_size[g]
            name = f"/geoms/g{g}"
            handle = None
            try:
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    handle = self.server.scene.add_box(
                        name, color=color,
                        dimensions=(float(size[0]) * 2, float(size[1]) * 2, float(size[2]) * 2),
                        opacity=opacity)
                elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                    handle = self.server.scene.add_icosphere(
                        name, radius=float(size[0]), color=color, opacity=opacity)
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    handle = self.server.scene.add_cylinder(
                        name, radius=float(size[0]), height=float(size[1]) * 2,
                        color=color, opacity=opacity)
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                    handle = self.server.scene.add_cylinder(
                        name, radius=float(size[0]), height=float(size[1]) * 2,
                        color=color, opacity=opacity)
                else:
                    continue  # plane (we draw a grid) and meshes: see litsim.assets
            except Exception:
                continue
            self._handles.append((g, handle))

    # ---------- controls ----------
    def _build_gui(self):
        m = self.model
        self.play = self.server.gui.add_button("Pause", color="green")
        self.reset = self.server.gui.add_button("Reset")
        self.status = self.server.gui.add_markdown("**t** 0.00 s")
        folder = self.server.gui.add_folder(f"Actuators ({m.nu})", expand_by_default=True)
        for u in range(m.nu):
            jid = int(m.actuator_trnid[u, 0])
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"act{u}"
            lo, hi = (float(m.jnt_range[jid][0]), float(m.jnt_range[jid][1])) \
                if bool(m.jnt_limited[jid]) else (-180.0, 180.0)
            if hi - lo > 1e4:  # the unbounded -36000/36000 default
                lo, hi = -180.0, 180.0
            step = (hi - lo) / 200.0
            with folder:
                slider = self.server.gui.add_slider(f"{jname} (unit)", lo, hi, step, 0.0)
            self._sliders.append(slider)
            self._ranges.append((lo, hi))

        def _toggle(_event):
            self.running = not self.running
            self.play.label = "Play" if not self.running else "Pause"
            self.play.color = "orange" if not self.running else "green"

        def _do_reset(_event):
            mujoco.mj_setConst(self.model, self.scene.data)

        try:
            self.play.on_click(_toggle)
            self.reset.on_click(_do_reset)
        except Exception:
            pass

    # ---------- simulation ----------
    def step_once(self, n_sub: int = 1):
        d = self.scene.data
        if self.running and self.model.nu > 0:
            ctrl = np.zeros(self.model.nu)
            for u in range(self.model.nu):
                ctrl[u] = float(getattr(self._sliders[u], "value", 0.0))
            self.scene.step(ctrl, n=n_sub)
        for g, handle in self._handles:
            try:
                handle.position = tuple(float(x) for x in d.geom_xpos[g])
                quat = _rotmat_to_quat_wxyz(d.geom_xmat[g].reshape(3, 3))
                if int(self.model.geom_type[g]) in (
                        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                        int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                    quat = _quat_mul_wxyz(quat, _Y_UP_TO_Z_UP)
                handle.wxyz = quat
            except Exception:
                pass
        self.status.content = (
            f"**t** {d.time:.2f} s · **steps** {self.scene.steps:,} · "
            f"**{self.model.nq} DoF** · CPU physics, 0 GPU")
        self.frames += 1

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.step_once(n_sub=max(1, int(1.0 / (self.fps * self.model.opt.timestep))))
            except Exception:
                pass
            time.sleep(max(0.0, 1.0 / self.fps - (time.perf_counter() - t0)))

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            self.server.stop()
        except Exception:
            pass
