"""Separate the two suspects: is the arm failing in IK (kinematics) or in
tracking (actuator gain)? Kinematics first, in a pure mj_forward loop."""
import math, sys, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene

ARM_R = open("/dev/stdin").read() if False else """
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
    <position name="p3" joint="p3" kp="20" kv="1.0" ctrlrange="-2.79 2.79"/>
  </actuator>
</mujoco>
""".replace('joint="p3"', 'joint="j3"')

tgt = np.array([0.30, 0.10, 0.25])
sc = Scene(ARM_R, "arm"); m, d = sc.model, sc.data
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
print("reached by the arm: 2 links of 0.25 m from the shoulder at z=%.2f" % d.xpos[bid][2])

def jac():
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jp, jr, bid)
    return jp[:, :m.nu]

# --- kinematic Gauss-Newton with line search, no dynamics at all ---
for lam in [1e-3, 1e-2]:
    q = d.qpos[:m.nu].copy()
    d.qpos[:m.nu] = q; mujoco.mj_forward(m, d)
    err = d.xpos[bid] - tgt
    path = [float(np.linalg.norm(err))]
    for it in range(200):
        d.qpos[:m.nu] = q; mujoco.mj_forward(m, d)
        e = d.xpos[bid] - tgt
        J = jac()
        dq = -np.linalg.solve(J.T @ J + lam*np.eye(m.nu), J.T @ e)
        best_q, best_n = q, float(np.linalg.norm(e))
        for a in (1.0, 0.5, 0.2, 0.08):        # backtracking
            qa = np.clip(q + a*dq, m.jnt_range[:m.nu,0], m.jnt_range[:m.nu,1])
            d.qpos[:m.nu] = qa; mujoco.mj_forward(m, d)
            n = float(np.linalg.norm(d.xpos[bid] - tgt))
            if n < best_n: best_q, best_n = qa, n; break
        q = best_q
        if best_n < 1e-5: break
    d.qpos[:m.nu] = q; mujoco.mj_forward(m, d)
    print("kinematic IK  lam=%.0e  iters %3d  err %.2e  q=%s  hand=%s" %
          (lam, it+1, float(np.linalg.norm(d.xpos[bid]-tgt)), np.round(q,3), np.round(d.xpos[bid],3)))

# --- now dynamics: hold that solution with the position actuators ---
q_sol = q.copy()
s = Scene(ARM_R, "arm"); d = s.data
mujoco.mj_forward(s.model, d)
for kp_probe, kv_probe in [(40.0, 2.0)]:
    hold = 0.0
    while d.time < 4.0:
        s.step(q_sol)
        e = float(np.linalg.norm(d.xpos[bid] - tgt))
        hold = hold + s.model.opt.timestep if e < 0.05 else 0.0
    print("tracking the IK solution with kp=%.0f kv=%.1f: err %.4f hold %.2f s  qpos=%s" %
          (kp_probe, kv_probe, e, hold, np.round(d.qpos[:3], 3)))
