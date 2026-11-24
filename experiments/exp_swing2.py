"""Swing-up, second attempt, based on the first experiment:
  - running angle cost HURTS (a pendulum must swing away to gain energy)
  - at exactly hanging, sin(theta)=0 so a smooth cost has zero gradient: the
    first backward pass returns k=0 and iLQR cannot leave. Only a non-zero
    initial guess can break that symmetry.
So: terminal-only cost, and initial guesses built from the physics. The pole's
natural frequency about hanging is sqrt(m l g / I) = 4.04 rad/s (period 1.55 s
for this model), so a sinusoidal guess near that frequency pumps energy.
"""
import math, sys, time
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from litsim.control import ilqr, replay

N, DT = 800, 0.01                      # 8 s: about 5 natural periods
m_p, l_p, g = 0.1, 0.6, 9.8066
W0 = math.sqrt(m_p * l_p * g / (m_p * l_p ** 2))
print("pole natural frequency %.3f rad/s, period %.3f s, horizon %.1f s = %.1f periods"
      % (W0, 2 * math.pi / W0, N * DT, N * DT * W0 / (2 * math.pi)), flush=True)

def off(th):
    return abs(float(((th + math.pi) % (2 * math.pi)) - math.pi))

def cost_terminal_only(x, u, t, terminal):
    e = 1.0 - math.cos(float(x[1]))
    pen = 1e-4 * float(np.sum(u ** 2))
    if terminal:
        return 300.0 * e ** 2 + 30.0 * float(np.sum(x[2:] ** 2)) + pen
    return pen

def trial(tag, th0, u_init, iters=60):
    s = Scene(CARTPOLE, "cp")
    s.data.qpos[:] = [0.0, th0]; s.data.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    x0 = np.concatenate([s.data.qpos.copy(), s.data.qvel.copy()])
    t0 = time.perf_counter()
    pl = ilqr(s, x0, cost_terminal_only, horizon=N, iters=iters, reg=1e-5,
              u_init=u_init)
    xf = replay(s, pl["us"], x0)[-1]
    d = off(float(xf[1]))
    print("  %-40s cost %8.2f -> %7.3f in %2d its %5.1fs | off %.4f rad  %s"
          % (tag, pl["costs"][0], pl["cost"], pl["iterations"],
             time.perf_counter() - t0, d, "OK" if d < 0.3 else "-"), flush=True)
    return d, pl

t = np.arange(N) * DT
print("\nfrom EXACTLY hanging (theta = pi), resonant guesses:")
best = (9.9, None)
for amp in (0.5, 1.2, 2.0):
    for ph in (0.0, math.pi / 2):
        for w_scaled in (0.8, 1.0, 1.3):
            u0 = amp * np.sin(w_scaled * W0 * t + ph).reshape(N, 1)
            d, pl = trial("sin %.1fx f0, amp %.1f, ph %.0f deg" % (w_scaled, amp, ph * 57.3),
                          math.pi, u0)
            if d < best[0]: best = (d, pl)

print("\nfrom EXACTLY hanging, multi-start random (12 seeds, 25 its each):")
ds = []
for seed in range(12):
    rng = np.random.default_rng(seed)
    u0 = rng.uniform(-2, 2, (N, 1))
    d, _ = trial("random seed %d" % seed, math.pi, u0, iters=25)
    ds.append(d)
ds.sort()
print("  best of 12: %.3f rad, median %.3f rad" % (ds[0], ds[len(ds) // 2]), flush=True)

print("\nfrom 0.02 rad off hanging (real sensor noise), terminal-only:")
for th0 in (math.pi - 0.02, math.pi - 0.1):
    trial("start %.3f rad, zero guess" % th0, th0, np.zeros((N, 1)))
    trial("start %.3f rad, resonant guess" % th0, th0,
          1.2 * np.sin(W0 * t).reshape(N, 1))
print("\nbest from exactly hanging: %.4f rad off upright" % best[0], flush=True)
