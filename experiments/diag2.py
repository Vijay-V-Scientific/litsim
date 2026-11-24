import sys, math, itertools, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim import robots
from litsim.tasks import CartpoleSwingUp, ArmReach

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

# ================= ARM: true workspace (copy, not view) =================
sc = robots.load("arm"); m, d = sc.model, sc.data
hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
rng = np.random.default_rng(0); pts = []
for _ in range(20000):
    d.qpos[:] = rng.uniform([-math.pi, -2.8, -2.8], [math.pi, 2.8, 2.8])
    mujoco.mj_forward(m, d)
    pts.append(d.xpos[hand].copy())
pts = np.array(pts)
r = np.hypot(pts[:, 0], pts[:, 1])
print("ARM workspace: radial from base %.2f-%.2f m, z %.2f-%.2f m" % (r.min(), r.max(), pts[:,2].min(), pts[:,2].max()))
print("             x %.2f..%.2f  y %.2f..%.2f" % (pts[:,0].min(), pts[:,0].max(), pts[:,1].min(), pts[:,1].max()))

# IK trace: is the arm moving at all?
e = ArmReach(seed=0, controller=lambda t: __import__("litsim.tasks", fromlist=["x"]).damped_ls_ik(t, kp=8.0))
e.reset()
hist = []
for i in range(1200):
    if e.done: break
    e.step()
    if i % 200 == 0:
        hist.append((round(e.t, 2), round(e._err(), 3), np.round(e.q, 2).tolist()))
print("\nIK trace (t, err_m, qpos):")
for h in hist: print("   ", h)
print("qvel after run:", np.round(e.qd, 3))

# ================= CARTPOLE: random gain search from hanging =================
best = []
rng2 = np.random.default_rng(7)
for trial in range(120):
    kp_th, kd_th = rng2.uniform(5, 60), rng2.uniform(1, 15)
    kp_x, kd_x = rng2.uniform(2, 40), rng2.uniform(1, 15)
    pump = rng2.uniform(1, 30)
    cap = rng2.uniform(0.2, 1.0)
    gains = (kp_th, kd_th, kp_x, kd_x, pump, cap)
    succ, up = 0, 0.0
    for seed in range(3):
        e = CartpoleSwingUp(seed=seed, controller=None)
        e.reset()
        hold = 0.0
        while not e.done:
            th, thd, x, xd = wrap(float(e.q[1])), float(e.qd[1]), float(e.q[0]), float(e.qd[0])
            E = 0.5 * thd ** 2 + (math.cos(th) - 1.0)
            u = -pump * E * thd * math.cos(th) if abs(th) > cap else kp_th * th + kd_th * thd + kp_x * x + kd_x * xd
            e.step(np.array([np.clip(u / 10.0, -1.5, 1.5)]))
            if abs(th) < 0.21 and abs(x) < 0.3:
                hold += e.dt; up = max(up, hold)
            else:
                hold = 0.0
        succ += 1 if hold >= 1.0 else 0
    best.append((succ, round(up, 2), [round(g, 2) for g in gains]))
best.sort(key=lambda z: (-z[0], -z[1]))
print("\nCARTPOLE gain search, top 6 (successes/3, best_hold_s, [kp_th,kd_th,kp_x,kd_x,pump,capture]):")
for b in best[:6]: print("   ", b)
print("trials with 0 success:", sum(1 for b in best if b[0] == 0), "of", len(best))
