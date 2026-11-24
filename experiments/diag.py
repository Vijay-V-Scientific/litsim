import sys, math, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim import robots
from litsim.tasks import CartpoleSwingUp, ArmReach

# ---------- ARM: what is actually reachable? ----------
sc = robots.load("arm")
m, d = sc.model, sc.data
hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
print("joint names/axes/ranges:")
for j in range(m.njnt):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    print("  %-3s axis=%s limited=%s range=%s" % (nm, m.jnt_axis[j], m.jnt_limited[j], np.degrees(m.jnt_range[j]).round(0)))
sc.reset = None
mujoco.mj_forward(m, d)
print("\nhand at home:", d.xpos[hand].round(3), " base:", d.xpos[1].round(3))

rng = np.random.default_rng(0)
best, bestq, errs = 9.9, None, []
for _ in range(40000):
    q = rng.uniform([-math.pi, -2.8, -2.8], [math.pi, 2.8, 2.8])
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    p = d.xpos[hand]
    errs.append(p)
errs = np.array(errs)
print("hand reachable box: x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]" % (
    errs[:,0].min(), errs[:,0].max(), errs[:,1].min(), errs[:,1].max(),
    errs[:,2].min(), errs[:,2].max()))
print("dist from base xy: min %.2f max %.2f" % (np.hypot(errs[:,0],errs[:,1]).min(), np.hypot(errs[:,0],errs[:,1]).max()))

# ---------- CARTPOLE: is energy being pumped at all? ----------
print("\n--- cartpole energy trace, sign sweep ---")
for sign in [1, -1]:
    e = CartpoleSwingUp(seed=0, controller=None)
    e.reset()
    E0 = 0.5*float(e.qd[1])**2 + (math.cos(float(e.q[1])) - 1.0)
    trace = []
    n = 0
    while not e.done:
        th, thd, x, xd = float(e.q[1]), float(e.qd[1]), float(e.q[0]), float(e.qd[0])
        E = 0.5*thd*thd + (math.cos(th) - 1.0)
        u = sign * 8.0 * E * thd * math.cos(th)
        e.step(np.array([np.clip(u, -1, 1)]))
        trace.append(E)
        n += 1
        if n % 400 == 0: trace.append(999)
    print("sign=%+d  E: start %.3f  -> max %.3f (0 = upright at rest)  |x|max %.2f" % (
        sign, E0, max(t for t in trace if t < 900), max(abs(float(e.q[0])) for _ in [1])))
print("\nhanging rest E = -2, upright rest E = 0. Need E -> 0+ from -2.")
