import math, sys, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from litsim.control import lqr_gain, dls_ik

print("=== CARTPOLE balance by LQR, linearised at upright (default state) ===")
sc = Scene(CARTPOLE, "cp")
r = lqr_gain(sc.model, sc.data)
print("stable:", r["stable"], " eig_max %.3f" % r["eig_max"])
print("K =\n", np.round(r["K"], 2))
K = r["K"]

# simulate the LQR from a 20 deg push, no gravity compensation tricks
for push in [0.05, 0.2, 0.35, 0.6]:
    s = Scene(CARTPOLE, "cp"); d = s.data
    d.qpos[1] = push; mujoco.mj_forward(s.model, d)
    n = 0
    while d.time < 5.0:
        st = np.concatenate([d.qpos - r["q0"], d.qvel])
        s.step(-K @ st)
        n += 1
    print("  push %.2f rad -> |th| %.4f rad (%.2f deg), |x| %.3f m  %s" % (
        push, abs(d.qpos[1]), math.degrees(d.qpos[1]), abs(d.qpos[0]),
        "STABLE" if abs(d.qpos[1]) < 0.01 and abs(d.qpos[0]) < 0.01 else "FAILED"))

print("\n=== ARM: IK sign check with position actuators, radian ranges ===")
ARM_R = """
<mujoco model="arm"><compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.4 0.4 0.45 1"/>
    <body name="base" pos="0 0 0.05">
      <geom name="basegeom" type="cylinder" size="0.06 0.05" mass="2"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.2"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.8"/>
        <body name="link2" pos="0.25 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.79 2.79" damping="0.2"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0.25 0 0" size="0.022" mass="0.6"/>
          <body name="hand" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.79 2.79" damping="0.1"/>
            <geom name="g3" type="box" size="0.04 0.03 0.03" mass="0.3"/>
          </body></body></body></body>
  </worldbody>
  <actuator>
    <position name="p1" joint="j1" kp="40" kv="2.0" ctrlrange="-3.14 3.14"/>
    <position name="p2" joint="j2" kp="40" kv="2.0" ctrlrange="-2.79 2.79"/>
    <position name="p3" joint="j3" kp="20" kv="1.0" ctrlrange="-2.79 2.79"/>
  </actuator>
</mujoco>
"""
tgt = np.array([0.30, 0.10, 0.25])
s = Scene(ARM_R, "arm"); d = s.data
bid = mujoco.mj_name2id(s.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
mujoco.mj_forward(s.model, d)
qt = d.qpos.copy()
print("start hand:", np.round(d.xpos[bid], 3), " start err %.4f" % np.linalg.norm(d.xpos[bid]-tgt))
for i in range(4000):
    qt, err = dls_ik(s.model, d, "hand", tgt, lam=0.05, alpha=0.1, qtar=qt)
    s.step(qt)
    if i % 500 == 0:
        print("  t=%.2f err=%.4f hand=%s" % (d.time, err, np.round(d.xpos[bid], 3)))
print("FINAL err %.4f  -> %s" % (err, "REACH OK" if err < 0.05 else "STILL FAILING"))
