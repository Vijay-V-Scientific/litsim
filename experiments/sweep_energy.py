"""The energy-shaping swing-up has never worked here. Rather than tune blindly,
sweep the two things that can be wrong - the SIGN and the GAIN - and report the
best pole height each reaches. Energy: E = 0.5*thd^2 + (cos th - 1) is 0 at the
top, -2 hanging; the law is u = -k*E*thd*cos(th)."""
import math, sys
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim import tasks
from litsim.core import Scene, CARTPOLE

def run(k, sign, clip=2.0, seed=0, T=8.0, dt=0.01):
    s = Scene(CARTPOLE, "cp"); d = s.data
    rng = np.random.default_rng(seed)
    d.qpos[:] = [0.0, math.pi + rng.uniform(-0.05, 0.05)]
    d.qvel[:] = rng.uniform(-0.2, 0.2, 2)
    mujoco.mj_forward(s.model, d)
    best = -9.0
    for _ in range(int(T / dt)):
        th, thd = float(d.qpos[1]), float(d.qvel[1])
        x, xd = float(d.qpos[0]), float(d.qvel[0])
        E = 0.5 * thd * thd + (math.cos(th) - 1.0)
        if abs(((th + math.pi) % (2 * math.pi)) - math.pi) < 0.35:
            u = 40.0 * th + 8.0 * thd + 10.0 * x + 4.0 * xd
        else:
            u = sign * k * E * thd * math.cos(th)
        s.step([float(np.clip(u, -clip, clip))])
        if not np.all(np.isfinite(d.qpos)):
            return None, None
        best = max(best, math.cos(float(d.qpos[1])))
    return best, abs(float(((float(d.qpos[1]) + math.pi) % (2*math.pi)) - math.pi))

print("  %-8s %-6s %8s %10s" % ("sign", "gain", "max cos", "final off upright"), flush=True)
best = (-9, None)
for sign in (+1, -1):
    for k in (1.0, 4.0, 12.0, 40.0, 120.0):
        c, off = run(k, sign)
        if c is None:
            print("  %+d      %6.0f   diverged" % (sign, k), flush=True); continue
        print("  %+d      %6.0f   %8.3f   %8.3f rad" % (sign, k, c, off), flush=True)
        if c > best[0]: best = (c, (sign, k))
print("  best: sign %+d gain %.0f reaching max cos %.3f" % (best[1][0], best[1][1], best[0]), flush=True)
