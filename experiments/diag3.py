import math, numpy as np, sys
sys.path.insert(0, ".")
from litsim.core import Scene
import mujoco

DEG = """<mujoco><worldbody><body><joint name="j" type="hinge" range="-3.14 3.14"/>
<geom type="capsule" size="0.02 0.2" mass="0.5"/></body></worldbody></mujoco>"""
RAD = """<mujoco><compiler angle="radian"/><worldbody><body><joint name="j" type="hinge" range="-3.14 3.14"/>
<geom type="capsule" size="0.02 0.2" mass="0.5"/></body></worldbody></mujoco>"""
for tag, xml in [("no compiler (default degrees)", DEG), ('compiler angle="radian"', RAD)]:
    m = mujoco.MjModel.from_xml_string(xml)
    print("%-34s jnt_range in model = %s rad  (= %.1f deg)" % (tag, np.round(m.jnt_range[0], 5), math.degrees(m.jnt_range[0][1])))

print("\n=> MJCF angle defaults to DEGREES. My ARM/ARM_POS 'radian' ranges were ~60x too small.\n")

# Now the arm again with degree-correct ranges + a position actuator whose ctrl IS radians
ARM3 = """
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
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.8 2.8" damping="0.2"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0.25 0 0" size="0.022" mass="0.6"/>
          <body name="hand" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.8 2.8" damping="0.1"/>
            <geom name="g3" type="box" size="0.04 0.03 0.03" mass="0.3"/>
          </body></body></body></body>
  </worldbody>
  <actuator>
    <position name="p1" joint="j1" kp="30" kv="1.5" ctrlrange="-3.14 3.14"/>
    <position name="p2" joint="j2" kp="30" kv="1.5" ctrlrange="-2.8 2.8"/>
    <position name="p3" joint="j3" kp="15" kv="0.8" ctrlrange="-2.8 2.8"/>
  </actuator>
</mujoco>
"""
sc = Scene(ARM3, "arm3"); m, d = sc.model, sc.data
print("arm3 jnt_range (rad):", np.round(m.jnt_range, 3).tolist())

def ik_run(kp, alpha, lam, tgt, tmax=4.0):
    sc = Scene(ARM3, "arm3"); m, d = sc.model, sc.data
    ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    mujoco.mj_forward(m, d)
    qtar = d.qpos.copy(); hold = 0.0
    while d.time < tmax:
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, ee)
        J = jacp[:, :m.nu]
        dq = J.T @ np.linalg.solve(J@J.T + lam*np.eye(3), d.xpos[ee] - tgt)
        qtar = np.clip(qtar + alpha*dq, m.jnt_range[:m.nu, 0], m.jnt_range[:m.nu, 1])
        sc.step(qtar)
        e = float(np.linalg.norm(d.xpos[ee] - tgt))
        hold = hold + m.opt.timestep if e < 0.05 else 0.0
    return e, hold, d.qpos.copy()

print("\n=== arm3 IK with correct radian ranges ===")
rng = np.random.default_rng(0)
for alpha in [0.02, 0.05, 0.15]:
    ok = 0; errs = []
    for seed in range(6):
        ang = rng.uniform(-2.2, 2.2); rad = rng.uniform(0.15, 0.45); z = rng.uniform(0.05, 0.35)
        tgt = np.array([rad*math.cos(ang), rad*math.sin(ang), z])
        e, hold, q = ik_run(1.0, alpha, 0.02, tgt)
        errs.append(round(e, 4)); ok += hold >= 0.5
    print("  alpha=%.2f  success %d/6  errs=%s" % (alpha, ok, errs))
e, hold, q = ik_run(1.0, 0.05, 0.02, np.array([0.3, 0.1, 0.25]))
print("  single: err %.4f hold %.2f s qpos %s" % (e, hold, np.round(q, 3)))
