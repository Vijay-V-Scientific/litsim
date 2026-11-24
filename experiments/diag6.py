"""Which way is up? LQR at the true upright, and IK via scipy."""
import math, sys, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from scipy.optimize import least_squares

sc = Scene(CARTPOLE, "cp"); m, d = sc.model, sc.data
tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pole")
for q1 in [0.0, math.pi]:
    d.qpos[:] = [0, q1]; mujoco.mj_forward(m, d)
    print("crank hinge = %+.3f rad  ->  pole body world position y=%+.3f  z=%+.3f  %s"
          % (q1, d.xpos[tip][1], d.xpos[tip][2],
             "POLE UP" if d.xpos[tip][1] > 0.1 else "pole hanging down"))
print("\n=> so the DEFAULT (all-zero) state is pole-hanging = a naturally stable")
print("   equilibrium. My earlier LQR test drove qpos[1] to ~0, i.e. it just")
print("   returned the pole to rest. Balance must be linearised at qpos[1] = pi.")

d.qpos[:] = [0.0, math.pi]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
print("\npole tip at hinge=pi:", np.round(d.xpos[tip], 3))

# ---- linearise at UPRIGHT and check the eigenvalues really are unstable open-loop
from litsim.control import linearise
A, B = linearise(m, d)
print("open-loop eigenvalues at upright:", np.round(np.linalg.eigvals(A), 2))
import scipy.linalg
Q = np.diag([50.0, 20.0, 1.0, 1.0]); R = np.diag([0.05])
P = scipy.linalg.solve_continuous_are(A, B, Q, R)
K = np.linalg.solve(R, B.T @ P)
cl = np.linalg.eigvals(A - B @ K)
print("K =", np.round(K, 2), " closed-loop eig:", np.round(cl, 2))

r = Scene(CARTPOLE, "cp"); r.data.qpos[:] = [0.0, math.pi]; mujoco.mj_forward(r.model, r.data)
print("\n--- balance from pushes about UPRIGHT (qpos[1] = pi) ---")
for push in [0.05, 0.2, 0.4, 0.7, 1.2]:
    s = Scene(CARTPOLE, "cp"); dd = s.data
    dd.qpos[:] = [0.0, math.pi + push]; mujoco.mj_forward(s.model, dd)
    while dd.time < 6.0:
        st = np.concatenate([dd.qpos - np.array([0.0, math.pi]), dd.qvel])
        s.step(-K @ st)
    off = abs(((dd.qpos[1] - math.pi + math.pi) % (2*math.pi)) - math.pi)
    print("  push %+.2f rad -> pole %.4f rad from upright, cart %.4f m  %s" %
          (push, off, abs(dd.qpos[0]), "BALANCED" if off < 0.02 and abs(dd.qpos[0]) < 0.02 else "FAILED"))
