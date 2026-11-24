import sys, math, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim import tasks
from litsim.tasks import CartpoleSwingUp, ArmReach, Task

# ---- swing-up: sweep gains, score = upright time, must start hanging down ----
def run_env(env):
    env.reset(); n = 0
    while not env.done and n < 20000:
        env.step(); n += 1
    return env

def swingup_trial(gains, seed):
    kp_th, kd_th, kp_x, kd_x, pump = gains
    env = run_env(CartpoleSwingUp(seed=seed, controller=None))
    # re-run with a hand-made controller using these gains
    env = CartpoleSwingUp(seed=seed, controller=None)
    env.reset()
    def ctrl(t):
        th, thd = float(t.q[1]) - math.pi if abs(float(t.q[1])) > 1.5 else float(t.q[1]), float(t.qd[1])
        return np.array([0.0])
    return env

print("--- does it start HANGING DOWN? ---")
e = CartpoleSwingUp(seed=0, controller=None)
o = e.reset()
print("initial pole angle deg:", round(math.degrees(o["pole_angle"]), 1), "reward t0:", round(e.reward(), 3))

print("\n--- energy pump alone, from hanging (no balance term) ---")
for pump in [1, 3, 6, 10, 20]:
    best = None
    for seed in range(4):
        e = CartpoleSwingUp(seed=seed, controller=None)
        e.reset()
        up_t = 0.0
        while not e.done:
            th, thd = float(e.q[1]), float(e.qd[1])
            E = 0.5*thd*thd + (math.cos(th) - 1.0)
            u = np.array([-pump * E * thd * math.cos(th)])
            e.step(np.clip(u, -1, 1))
            if abs(th) < 0.35: up_t += e.dt
        best = max(best or 0, up_t)
    print("pump=%2d  best upright time over 4 seeds: %.2f s" % (pump, best))

print("\n--- arm-reach IK sweep: final error (m) over 5 seeds ---")
for kp in [2.0, 5.0, 8.0, 15.0, 30.0]:
    errs = []
    for seed in range(5):
        def c(t, kp=kp): return tasks.damped_ls_ik(t, kp=kp)
        e = ArmReach(seed=seed, controller=c)
        e.reset()
        while not e.done: e.step()
        errs.append(e._err())
    ok = sum(1 for x in errs if x < 0.05)
    print("kp=%5.1f  err %s  within 5cm: %d/5" % (kp, [round(x,3) for x in errs], ok))
