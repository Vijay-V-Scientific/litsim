"""What does the swing-up actually need? Three hypotheses, measured:
 (1) exactly-hanging is a singular start -> a near-hanging start should work
 (2) the zero initial guess is the problem -> a random guess should help
 (3) the running-cost shape is wrong -> an energy target should fix it
"""
import math, sys, time
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE
from litsim.control import ilqr, replay

N, DT = 400, 0.01
POT_U = 0.6 * 1.0 * 2.0            # m_p l_p g for upright - hanging (units of this model)
def make(th):
    s = Scene(CARTPOLE, "cp")
    s.data.qpos[:] = [0.0, th]; s.data.qvel[:] = 0
    mujoco.forward = None if False else mujoco.mj_forward(s.model, s.data) or None
    return s, np.concatenate([s.data.qpos.copy(), s.data.qvel.copy()])

def angle_off(th):
    return abs(float(((th + math.pi) % (2 * math.pi)) - math.pi))

def run(tag, th0, cost, u_init=None, iters=40, reg=1e-4):
    s, x0 = make(th0)
    t0 = time.perf_counter()
    pl = ilqr(s, x0, cost, horizon=N, iters=iters, reg=reg, u_init=u_init)
    states = replay(s, pl["us"], x0)
    xf = states[-1]
    print("  %-34s cost %9.3f -> %9.3f in %2d its %5.1fs | off upright %.3f rad, tip z %.3f  %s"
          % (tag, pl["costs"][0], pl["cost"], pl["iterations"], time.perf_counter() - t0,
             angle_off(float(xf[1])), 0.8 + 0.6 * math.cos(float(xf[1])),
             "OK" if angle_off(float(xf[1])) < 0.3 else "-"), flush=True)
    return pl, xf

def pole_energy(x):
    """Total mechanical energy of the pole relative to hanging, using the model's
    own numbers (m=0.1 kg, length 0.6, g=9.8066)."""
    th, thd = float(x[1]), float(x[3])
    return 0.1 * 9.8066 * 0.6 * (1 - math.cos(th)) + 0.5 * 0.1 * 0.6 ** 2 * thd ** 2

def c_angle(x, u, t, terminal):
    e = 1.0 - math.cos(float(x[1])); pen = 1e-3 * float(np.sum(u ** 2))
    if terminal: return 200.0 * e ** 2 + 20.0 * float(np.sum(x[2:] ** 2)) + pen
    return 2.0 * e + pen

def c_runless(x, u, t, terminal):
    e = 1.0 - math.cos(float(x[1])); pen = 1e-3 * float(np.sum(u ** 2))
    if terminal: return 200.0 * e ** 2 + 20.0 * float(np.sum(x[2:] ** 2)) + pen
    return pen                      # no running angle cost at all

def c_energy(x, u, t, terminal):
    pen = 1e-3 * float(np.sum(u ** 2))
    tgt = 0.1 * 9.8066 * 0.6 * 2.0
    if terminal:
        e = 1.0 - math.cos(float(x[1]))
        return 200.0 * e ** 2 + 20.0 * float(np.sum(x[2:] ** 2)) + pen
    return 2.0 * (pole_energy(x) - tgt) ** 2 + pen

print("hypothesis 1: is exactly-hanging singular?  (vary the start angle)")
for th0 in [math.pi, math.pi - 0.05, math.pi - 0.2, math.pi - 0.5, math.pi - 1.0]:
    run("start %.3f rad, angle cost" % th0, th0, c_angle)

print("\nhypothesis 2: does a non-zero initial guess rescue the exact hang?")
for seed in range(4):
    rng = np.random.default_rng(seed)
    run("start pi, random u guess seed %d" % seed, math.pi, c_angle,
        u_init=rng.uniform(-1.5, 1.5, (N, 1)))

print("\nhypothesis 3: is the running angle cost the problem?")
for th0 in [math.pi, math.pi - 0.2]:
    run("start %.3f, no running cost" % th0, th0, c_runless)
    run("start %.3f, energy target" % th0, th0, c_energy)
run("start pi, energy + random guess", math.pi, c_energy,
    u_init=np.random.default_rng(7).uniform(-1.5, 1.5, (N, 1)))

print("\nplant authority check: max torque the cart can put on the pole")
s = Scene(CARTPOLE, "cp")
for u in [0.5, 1.0, 2.0]:
    for th0 in [math.pi, math.pi / 2]:
        s.data.qpos[:] = [0.0, th0]; s.data.qvel[:] = 0
        s.data.ctrl[:] = [u]; mujoco.mj_forward(s.model, s.data)
        print("  u=%.1f at theta=%.2f -> cart acc %+.3f, pole acc %+.3f rad/s^2"
              % (u, th0, s.data.qacc[0], s.data.qacc[1]), flush=True)
