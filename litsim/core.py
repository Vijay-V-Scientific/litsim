"""LitSim core: MuJoCo physics, no GPU, no window, no Qt.
A scene is an MJCF string. Step it, read state, get metrics."""
from __future__ import annotations
import os, time
import mujoco

CARTPOLE = """
<mujoco model="cartpole">
  <option timestep="0.01" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.4 0.4 0.45 1"/>
    <!-- The cart runs on a raised rail (visual geoms only, so they add
         nothing for the solver). The height is not cosmetic: the pole hangs
         0.62 m below its pivot, so a ground-level cart starts with the pole
         buried in the floor, and contact forces fight any swing-up. Pivot at
         z = 0.80 leaves 0.18 m of clearance. -->
    <geom name="rail" type="box" size="0.6 0.02 0.02" pos="0 0 0.75"
          contype="0" conaffinity="0" rgba="0.35 0.55 0.85 1"/>
    <geom name="post1" type="box" size="0.02 0.02 0.38" pos="-0.58 0 0.38"
          contype="0" conaffinity="0" rgba="0.35 0.55 0.85 1"/>
    <geom name="post2" type="box" size="0.02 0.02 0.38" pos="0.58 0 0.38"
          contype="0" conaffinity="0" rgba="0.35 0.55 0.85 1"/>
    <body name="cart" pos="0 0 0.75">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.05"/>
      <geom name="cartgeom" type="box" size="0.1 0.1 0.05" mass="1"/>
      <body name="pole" pos="0 0 0.05">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
        <!-- the rod is attached above the cart in a real rig; leaving it in
             contact it presses on the cart's top edge every time it passes
             horizontal, which is an artefact of a 2-body model and a
             discontinuity a trajectory optimiser should not have to fight -->
        <geom name="polegeom" type="capsule" fromto="0 0 0 0 0 0.6" size="0.02"
              mass="0.1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <!-- an explicit, limited force range: a planner needs to know the actuator's
       real authority, and an unlimited motor has ctrlrange 0 0, which is a trap -->
  <actuator><motor name="push" joint="slider" gear="10"
                   ctrllimited="true" ctrlrange="-2 2" forcerange="-20 20"/></actuator>
</mujoco>
"""

# Three links, three moving joints: base yaw, shoulder pitch, elbow pitch. The
# end-effector is a body AFTER j3, so its position really depends on all three
# (a joint does not move the body it belongs to -- putting j3 on the hand made
# the hand's Jacobian rank-deficient and the workspace a surface, not a volume).
# <compiler angle="radian"/> because MJCF defaults to DEGREES: without it a
# range of "3.14" silently means 3.14 degrees, i.e. 60x too small.
ARM = """
<mujoco model="arm">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.4 0.4 0.45 1"/>
    <body name="base" pos="0 0 0.05">
      <geom name="basegeom" type="cylinder" size="0.06 0.05" mass="2"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.3"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0 0 0.28" size="0.032" mass="0.9"/>
        <body name="link2" pos="0 0 0.28">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.79 2.79" damping="0.3"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0.25 0 0" size="0.026" mass="0.6"/>
          <body name="link3" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.79 2.79" damping="0.15"/>
            <geom name="g3" type="capsule" fromto="0 0 0 0.25 0 0" size="0.021" mass="0.4"/>
            <site name="ee" pos="0.26 0 0" size="0.013" rgba="0.9 0.25 0.25 1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="p1" joint="j1" kp="60" kv="4" ctrlrange="-3.14 3.14" forcerange="-80 80"/>
    <position name="p2" joint="j2" kp="60" kv="4" ctrlrange="-2.79 2.79" forcerange="-80 80"/>
    <position name="p3" joint="j3" kp="30" kv="2" ctrlrange="-2.79 2.79" forcerange="-40 40"/>
  </actuator>
</mujoco>
"""


def rss_mib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return -1.0


class Scene:
    """One simulator instance: load, step, observe. Nothing else needed."""

    def __init__(self, xml: str, name: str = "scene"):
        t0 = time.perf_counter()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.name = name
        self.load_seconds = time.perf_counter() - t0
        self.steps = 0
        # positions, site poses and body frames are only meaningful after a
        # forward pass; without this a caller reading state at t=0 sees zeros
        mujoco.mj_forward(self.model, self.data)

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    @property
    def nu(self) -> int:
        return int(self.model.nu)

    def step(self, action=None, n: int = 1, cold: bool = False):
        """Advance the simulation. cold=True zeroes the contact-solver
        warm-start before each mj_step, making the step a pure function of
        (q, v, u) - the same rule a planner scores its plans with, so a plan
        replays as predicted. The cost is a few more solver iterations per
        step; the default keeps MuJoCo's faster warm-started stepping."""
        if action is not None:
            self.data.ctrl[:] = action
        for _ in range(n):
            if cold:
                self.data.qacc_warmstart[:] = 0.0
            mujoco.mj_step(self.model, self.data)
            self.steps += 1

    def joint_positions(self):
        return self.data.qpos.copy()

    def joint_velocities(self):
        return self.data.qvel.copy()

    def site_pos(self, name: str):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return self.data.site_xpos[sid].copy() if sid >= 0 else None


def bench(xml: str, name: str, seconds_of_sim: float = 10.0):
    s = Scene(xml, name)
    dt = s.model.opt.timestep
    n = int(seconds_of_sim / dt)
    t0 = time.perf_counter()
    s.step(n=n)
    wall = time.perf_counter() - t0
    return {
        "name": name,
        "load_s": round(s.load_seconds, 4),
        "dof": s.nq,
        "actuators": s.nu,
        "timestep": dt,
        "sim_seconds": seconds_of_sim,
        "wall_seconds": round(wall, 3),
        "realtime_factor": round(seconds_of_sim / wall, 1),
        "steps_per_sec": int(n / wall),
        "rss_mib_after": round(rss_mib(), 1),
    }
