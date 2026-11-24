"""Two measurements before changing the test:
 1. Is modal_frequencies() right? Compare it with the period of a real small
    swing simulated in MuJoCo, and with the rod formula sqrt(m g l_c / I_pivot).
    (My first expectation of 4.043 rad/s was the POINT-MASS value; the pole is
    a capsule, i.e. a rod, so the correct number is different.)
 2. A swing-up cost that also brings the cart home, so the handoff to LQR is
    given a state LQR can actually hold.
"""
import math, sys, time
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from litsim import control

print("1. small-swing period, measured in the simulator")
for amp in (0.02, 0.05):
    s = Scene(CARTPOLE, "sw")
    s.data.qpos[:] = [0.0, math.pi + amp]; s.data.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    prev, cross = None, []
    for _ in range(6000):
        s.step([0.0])
        th = float(s.data.qpos[1]) - math.pi
        if prev is not None and prev < 0 <= th and len(cross) < 5:
            cross.append(s.data.time - (th / (th - prev)) * 0.01)
        prev = th
        if len(cross) >= 5:
            break
    per = (cross[-1] - cross[0]) / (len(cross) - 1) * 2
    print("   amp %.2f rad -> period %.4f s, frequency %.3f rad/s"
          % (amp, per, 2 * math.pi / per), flush=True)
m = Scene(CARTPOLE, "m")
low = Scene(CARTPOLE, "l"); low.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low.model, low.data)
print("   modal_frequencies() at hanging: %s rad/s" % control.modal_frequencies(low.model, low.data), flush=True)
mp, L = 0.1, 0.6
I_pivot = (1/12) * mp * L * L + mp * (L / 2) ** 2
print("   rod formula sqrt(m g l_c / I_pivot) = %.3f rad/s (point mass would be %.3f)"
      % (math.sqrt(mp * 9.8066 * (L / 2) / I_pivot), math.sqrt(9.8066 / L)), flush=True)

print("\n2. swing-up with the cart returned home (terminal cart term), 12 starts")
N, DT = 800, 0.01
m2 = Scene(CARTPOLE, "c").model
low2 = Scene(CARTPOLE, "l2"); low2.data.qpos[:] = [0, math.pi]
mujoco.mj_forward(low2.model, low2.data)
w0 = float(control.modal_frequencies(low2.model, low2.data)[0])
def cost(x, u, t, terminal):
    e = 1.0 - math.cos(float(x[1]))
    pen = 1e-4 * float(np.sum(u ** 2))
    if terminal:
        return (300.0 * e ** 2 + 30.0 * float(np.sum(x[2:] ** 2))
                + 20.0 * float(x[0] ** 2) + pen)
    return pen
for cart_w, hor in ((20.0, 800), (20.0, 1200), (60.0, 1200)):
    def cw(x, u, t, terminal, cw=cart_w):
        e = 1.0 - math.cos(float(x[1]))
        pen = 1e-4 * float(np.sum(u ** 2))
        if terminal:
            return (300.0 * e ** 2 + 30.0 * float(np.sum(x[2:] ** 2))
                    + cw * float(x[0] ** 2) + pen)
        return pen
    s = Scene(CARTPOLE, "cp")
    s.data.qpos[:] = [0.0, math.pi]; s.data.qvel[:] = 0
    mujoco.mj_forward(s.model, s.data)
    x0 = np.concatenate([s.data.qpos.copy(), s.data.qvel.copy()])
    g = control.pumping_guesses(1, hor, DT, w0)
    t0 = time.perf_counter()
    pl = control.plan_multistart(s, x0, cw, g, horizon=hor, iters=60, reg=1e-5)
    xf = control.replay(s, pl["us"], x0)[-1]
    off = abs(float(((xf[1] + math.pi) % (2*math.pi)) - math.pi))
    n_ok = sum(1 for tr in pl["tries"]
               if abs(((tr["final"][1] + math.pi) % (2*math.pi)) - math.pi) < 0.3
               and abs(tr["final"][0]) < 0.5)
    print("  cart_w %.0f, horizon %d: best off %.4f rad, cart %+.3f m; %d/%d "
          "starts reach upright AND home (%.0fs)"
          % (cart_w, hor, off, float(xf[0]), n_ok, len(g), time.perf_counter()-t0), flush=True)
