"""Tune two controllers numerically.
Energy (per m l^2, theta from UPRIGHT): E = 0.5 thd^2 + w2 (cos th - 1), w2 = g/l.
dE/dt = -(a/l) thd cos th, so a = +k E thd cos th RAISES E when E<0.  (verified)
Normalise En = E/w2 so the pump law is gain-scale invariant."""
import sys, math, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE

G, LC = 9.81, 0.30
W2 = G / LC

def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

# ---------- position-actuator arm: targets in radians, much easier to stabilise
ARM_POS = """
<mujoco model="arm_pos">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" rgba="0.4 0.4 0.45 1"/>
    <body name="base" pos="0 0 0.05">
      <geom name="basegeom" type="cylinder" size="0.06 0.05" mass="2"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.15"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" mass="0.8"/>
        <body name="link2" pos="0.25 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.8 2.8" damping="0.15"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0.25 0 0" size="0.022" mass="0.6"/>
          <body name="hand" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.8 2.8" damping="0.10"/>
            <geom name="g3" type="box" size="0.04 0.03 0.03" mass="0.3"/>
            <site name="ee" pos="0.04 0 0" size="0.012"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="p1" joint="j1" kp="8" kv="0.4" ctrlrange="-3.14 3.14"/>
    <position name="p2" joint="j2" kp="8" kv="0.4" ctrlrange="-2.8 2.8"/>
    <position name="p3" joint="j3" kp="4" kv="0.2" ctrlrange="-2.8 2.8"/>
  </actuator>
</mujoco>
"""

def arm_test(kp_ik, alpha, lam, seeds=8, tmax=6.0):
    ok = 0; errs = []
    for seed in range(seeds):
        sc = Scene(ARM_POS, "arm"); m, d = sc.model, sc.data
        ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        rng = np.random.default_rng(seed)
        ang = rng.uniform(-2.2, 2.2); rad = rng.uniform(0.24, 0.40); z = rng.uniform(0.06, 0.32)
        tgt = np.array([rad*math.cos(ang), rad*math.sin(ang), z])
        qtar = d.qpos.copy(); mujoco.mj_forward(m, d)
        hold = 0.0
        while d.time < tmax:
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jacp, jacr, ee)
            err = d.xpos[ee] - tgt
            J = jacp[:, :m.nu]
            dq = J.T @ np.linalg.solve(J @ J.T + lam*np.eye(3), err)
            qtar = np.clip(qtar + alpha*dq, m.jnt_range[:m.nu,0], m.jnt_range[:m.nu,1])
            sc.step(qtar)
            e = float(np.linalg.norm(d.xpos[ee] - tgt))
            hold = hold + sc.model.opt.timestep if e < 0.05 else 0.0
        errs.append(round(e, 4)); ok += hold >= 0.5
    return ok, errs

print("=== ARM with POSITION actuators + DLESSQ joint targets ===")
for kp_ik in [1.0, 3.0]:
    for alpha in [0.02, 0.05, 0.1]:
        ok, errs = arm_test(kp_ik, alpha, 0.05)
        print("  ik_kp=%.1f alpha=%.2f -> success %d/8 errs=%s" % (kp_ik, alpha, ok, errs))

# ---------- cartpole swing-up with normalised energy ----------
def swing(k, kp_th, kd_th, kp_x, kd_x, seeds=6, tmax=12.0, catch=0.3, catchv=4.0):
    succ = 0; holds = []; reached = 0
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        sc = Scene(CARTPOLE, "cp"); d = sc.data
        d.qpos[1] = math.pi + rng.uniform(-0.08, 0.08); d.qvel[:] = rng.uniform(-0.3, 0.3, 2)
        mujoco.mj_forward(sc.model, d)
        hold = 0.0; best = 0.0; minabs = 9.9
        while d.time < tmax and abs(d.qpos[0]) < 1.7:
            th, thd, x, xd = wrap(d.qpos[1]), d.qvel[1], d.qpos[0], d.qvel[0]
            En = 0.5*thd*thd/W2 + (math.cos(th) - 1.0)
            if abs(th) < catch and abs(thd) < catchv:
                u = kp_th*th + kd_th*thd + kp_x*x + kd_x*xd
            else:
                u = k*W2*En*thd*math.cos(th)
            sc.step(np.array([float(np.clip(u/10.0, -1.5, 1.5))]))
            th = wrap(d.qpos[1]); minabs = min(minabs, abs(th))
            if abs(th) < 0.21 and abs(d.qpos[0]) < 0.4:
                hold += sc.model.opt.timestep; best = max(best, hold)
            else:
                hold = 0.0
        reached += minabs < 0.3; succ += 1 if hold >= 1.0 else 0; holds.append(round(best, 2))
    return succ, reached, holds

print("\n=== CARTPOLE swing-up, normalised energy ===")
rng = np.random.default_rng(5); best = []
for _ in range(150):
    p = (rng.uniform(0.3, 4.0), rng.uniform(60, 220), rng.uniform(4, 30),
         rng.uniform(1, 25), rng.uniform(2, 20))
    s, r, h = swing(*p, seeds=3)
    best.append((s, r, max(h), [round(v,2) for v in p]))
best.sort(key=lambda z: (-z[0], -z[1], -z[2]))
for b in best[:8]:
    print("  succ=%d/3 reached=%d hold=%.2f  k=%.2f kp_th=%.0f kd_th=%.1f kp_x=%.1f kd_x=%.1f" % (b[0], b[1], b[2], *b[3]))
print("  zero-success trials:", sum(1 for b in best if b[0]==0), "of", len(best))
