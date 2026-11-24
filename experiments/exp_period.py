"""Confirm the small-swing period with no factor-of-two mistakes: record every
upward zero crossing of the angle over many swings and take the mean spacing."""
import math, sys
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from litsim import control

for amp in (0.02, 0.05, 0.10):
    s = Scene(CARTPOLE, "sw")
    s.data.qpos[:] = [0.0, math.pi + amp]; s.data.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    prev_t, prev = None, None
    ups = []
    for _ in range(20000):
        s.step([0.0])
        th = float(s.data.qpos[1]) - math.pi
        if prev is not None and prev < 0 <= th:
            if prev_t is not None:
                ups.append(s.data.time - prev_t)
            prev_t = s.data.time
        prev = th
    ups = ups[2:-1]
    print("amp %.2f rad: %d full periods measured, mean %.5f s -> omega %.4f rad/s"
          % (amp, len(ups), float(np.mean(ups)), 2 * math.pi / np.mean(ups)), flush=True)
low = Scene(CARTPOLE, "l"); low.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low.model, low.data)
print("modal_frequencies() : %.4f rad/s" % control.modal_frequencies(low.model, low.data)[0], flush=True)
mp, L, R = 0.1, 0.6, 0.03
I = 0.5 * mp * R ** 2 + mp * ((L - 2*R) ** 2 / 12 + ((L - 2*R) / 2 + R) ** 2)
print("rod/capsule formula : %.4f rad/s (point-mass value would be %.4f)"
      % (math.sqrt(mp * 9.8066 * ((L - 2*R) / 2 + R) / I), math.sqrt(9.8066 / L)), flush=True)
