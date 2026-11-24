"""LitSim robot library. Every robot is MJCF text — TLP can read, diff and
edit the design itself. Add a robot by adding a string."""
from __future__ import annotations

from .core import ARM, CARTPOLE  # re-exported so `from litsim.robots import ...` gets all

QUADROTOR = """
<mujoco model="quadrotor">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.4 0.4 0.45 1"/>
    <body name="drone" pos="0 0 0.3">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.5" diaginertia="0.0023 0.0023 0.004"/>
      <geom name="frame_x" type="box" size="0.09 0.015 0.012" rgba="0.2 0.4 0.9 1"/>
      <geom name="frame_y" type="box" size="0.015 0.09 0.012" rgba="0.2 0.4 0.9 1"/>
      <site name="r1" pos="0.09 0.09 0.02" size="0.025" rgba="0.9 0.2 0.2 0.5"/>
      <site name="r2" pos="-0.09 0.09 0.02" size="0.025" rgba="0.2 0.9 0.2 0.5"/>
      <site name="r3" pos="-0.09 -0.09 0.02" size="0.025" rgba="0.9 0.2 0.2 0.5"/>
      <site name="r4" pos="0.09 -0.09 0.02" size="0.025" rgba="0.2 0.9 0.2 0.5"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" site="r1" gear="0 0 1 0 0 0.05"  ctrlrange="0 8"/>
    <motor name="m2" site="r2" gear="0 0 1 0 0 -0.05" ctrlrange="0 8"/>
    <motor name="m3" site="r3" gear="0 0 1 0 0 0.05"  ctrlrange="0 8"/>
    <motor name="m4" site="r4" gear="0 0 1 0 0 -0.05" ctrlrange="0 8"/>
  </actuator>
</mujoco>
"""

QUADRUPED = """
<mujoco model="quadruped">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.4 0.4 0.45 1"/>
    <body name="trunk" pos="0 0 0.2">
      <freejoint/>
      <inertial pos="0 0 0" mass="3" diaginertia="0.015 0.03 0.035"/>
      <geom name="torso" type="box" size="0.16 0.09 0.035" rgba="0.75 0.35 0.2 1"/>
      <body name="FL_thigh" pos="0.12 0.075 -0.035">
        <joint name="FL_hip" type="hinge" axis="0 1 0" range="-90 90" damping="1.5"/>
        <geom name="FL_t" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.015" mass="0.4"/>
        <body name="FL_shin" pos="0 0 -0.07">
          <joint name="FL_knee" type="hinge" axis="0 1 0" range="-120 30" damping="1.0"/>
          <geom name="FL_s" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.013" mass="0.3"/>
        </body>
      </body>
      <body name="FR_thigh" pos="0.12 -0.075 -0.035">
        <joint name="FR_hip" type="hinge" axis="0 1 0" range="-90 90" damping="1.5"/>
        <geom name="FR_t" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.015" mass="0.4"/>
        <body name="FR_shin" pos="0 0 -0.07">
          <joint name="FR_knee" type="hinge" axis="0 1 0" range="-120 30" damping="1.0"/>
          <geom name="FR_s" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.013" mass="0.3"/>
        </body>
      </body>
      <body name="HL_thigh" pos="-0.12 0.075 -0.035">
        <joint name="HL_hip" type="hinge" axis="0 1 0" range="-90 90" damping="1.5"/>
        <geom name="HL_t" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.015" mass="0.4"/>
        <body name="HL_shin" pos="0 0 -0.07">
          <joint name="HL_knee" type="hinge" axis="0 1 0" range="-120 30" damping="1.0"/>
          <geom name="HL_s" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.013" mass="0.3"/>
        </body>
      </body>
      <body name="HR_thigh" pos="-0.12 -0.075 -0.035">
        <joint name="HR_hip" type="hinge" axis="0 1 0" range="-90 90" damping="1.5"/>
        <geom name="HR_t" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.015" mass="0.4"/>
        <body name="HR_shin" pos="0 0 -0.07">
          <joint name="HR_knee" type="hinge" axis="0 1 0" range="-120 30" damping="1.0"/>
          <geom name="HR_s" type="capsule" fromto="0 0 0 0 0 -0.07" size="0.013" mass="0.3"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="a_FL_hip" joint="FL_hip" gear="12"/>
    <motor name="a_FL_knee" joint="FL_knee" gear="12"/>
    <motor name="a_FR_hip" joint="FR_hip" gear="12"/>
    <motor name="a_FR_knee" joint="FR_knee" gear="12"/>
    <motor name="a_HL_hip" joint="HL_hip" gear="12"/>
    <motor name="a_HL_knee" joint="HL_knee" gear="12"/>
    <motor name="a_HR_hip" joint="HR_hip" gear="12"/>
    <motor name="a_HR_knee" joint="HR_knee" gear="12"/>
  </actuator>
</mujoco>
"""

LIBRARY = {
    "cartpole": CARTPOLE,
    "arm": ARM,
    "quadrotor": QUADROTOR,
    "quadruped": QUADRUPED,
}


def load(name: str):
    """Build a Scene from a library name."""
    from .core import Scene
    if name not in LIBRARY:
        raise KeyError(f"unknown robot '{name}'. Library: {sorted(LIBRARY)}")
    return Scene(LIBRARY[name], name)
