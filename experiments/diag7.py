import math, sys, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE, ARM

out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))

# 1. Geometry: where is the pole when qpos[1]=0 ?
sc = Scene(CARTPOLE, "cp"); m, d = sc.model, sc.data
tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pole")
for q1 in [0.0, math.pi / 2, math.pi]:
    d.qpos[:] = [0, q1]; mujoco.mj_forward(m, d)
    P("crank=%+.2f  pole tip world y=%+.3f z=%+.3f  -> %s"
      % (q1, d.xpos[tip][1], d.xpos[tip][2], "POLE UP" if d.xpos[tip][1] > 0.1 else
         ("pole sideways" if abs(d.xpos[tip][1]) <= 0.1 else "pole hanging")))
P("=> the all-zero state is the UPRIGHT equilibrium; my LQR test WAS balancing.")

# 2. Reachable workspace of the arm, by scanning its own joint space
s2 = Scene(ARM, "arm"); m2, d2 = s2.model, s2.data
hand = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "hand")
P("\narm jnt_range(rad):", np.round(m2.jnt_range, 3).tolist(), "nq", m2.nq, "nu", m2.nu)
rng = np.random.default_rng(0)
d.qpos[:m2.nq]
pts = []
for _ in range(4000):
    q = rng.uniform(m2.jnt_range[:m2.nu, 0], m2.jnt_range[:m2.nu, 1])
    d2.qpos[:m2.nu] = q
    mujoco.mj_forward(m2, d2)
    x, y, z = d2.xpos[hand].copy()
    pts.append((math.hypot(x, y), z))
pts = np.array(pts)
P("hand reach: horiz radius %.3f..%.3f m, z %.3f..%.3f m" %
  (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()))

# closest achievable distance to a requested point, by nearest-neighbour on the scan
for tgt in [(0.30, 0.10, 0.25), (0.30, 0.10, 0.20), (0.28, 0.0, 0.18), (0.20, 0.05, 0.20)]:
    r = math.hypot(tgt[0], tgt[1])
    dmin = np.min(np.hypot(pts[:, 0] - r, pts[:, 1] - tgt[2]))
    P("  target (%.2f, %.2f, %.2f): r=%.3f  closest scan point %.3f m  %s"
      % (*tgt, r, dmin, "reachable" if dmin < 0.02 else "OUTSIDE workspace"))

open("/tmp/diag7.txt", "w").write("\n".join(out))
print("written")
