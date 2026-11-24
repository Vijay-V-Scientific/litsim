"""Correct-physics tuning. Cartpole energy per unit m*l^2:
   E = 0.5*thd^2 + (g/l)*(cos th - 1)      (bottom = -g/l, top = 0)
   E_dot = -l? ... derived: E_dot = -m*l*thdot*xdot_acc*cos th
   => cart accel command u = +k*E*thdot*cos th raises E when E<0."""
import sys, math, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim import robots
from litsim.tasks import CartpoleSwingUp, ArmReach

G, LC = 9.81, 0.30

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def eval_swingup(k, kp_th, kd_th, kp_x, kd_x, cap, seeds=6, horizon=12.0, track=2.4):
    succ = 0; holds = []
    for seed in range(seeds):
        e = CartpoleSwingUp(seed=seed, controller=None); e.reset()
        hold = 0.0; best = 0.0
        while e.scene.data.time < horizon and abs(float(e.q[0])) < track:
            th, thd, x, xd = wrap(float(e.q[1])), float(e.qd[1]), float(e.q[0]), float(e.qd[0])
            E = 0.5 * thd * thd + (G / LC) * (math.cos(th) - 1.0)
            if abs(th) < cap and abs(thd) < 8.0:
                u = kp_th * th + kd_th * thd + kp_x * x + kd_x * xd
            else:
                u = k * E * thd * math.cos(th)
            e.step(np.array([float(np.clip(u / 10.0, -1.2, 1.2))]))
            th = wrap(float(e.q[1]))
            if abs(th) < 0.21 and abs(float(e.q[0])) < 0.4:
                hold += e.dt; best = max(best, hold)
            else:
                hold = 0.0
        holds.append(round(best, 2)); succ += 1 if hold >= 1.0 else 0
    return succ, best

print("--- sanity: one run with k=1.0, does E climb from -32.7 to ~0? ---")
e = CartpoleSwingUp(seed=0, controller=None); e.reset()
Es = []
for i in range(6000):
    if e.done: break
    th, thd = wrap(float(e.q[1])), float(e.qd[1])
    E = 0.5*thd*thd + (G/LC)*(math.cos(th)-1.0)
    Es.append(E)
    e.step(np.array([float(np.clip(1.0*E*thd*math.cos(th)/10.0, -1.2, 1.2))]))
print("E: start %.1f  min %.1f  max %.1f  end %.1f  (target 0 = upright)" % (Es[0], min(Es), max(Es), Es[-1]))
print("|th| deg min: %.1f" % math.degrees(min(abs(t) for t in [wrap(0)] )) if False else "")

print("\n--- swing-up random search (correct energy) ---")
rng = np.random.default_rng(3); best = []
for _ in range(200):
    p = (rng.uniform(0.1, 4.0), rng.uniform(20, 120), rng.uniform(2, 25),
         rng.uniform(2, 60), rng.uniform(2, 25), rng.uniform(0.15, 0.5))
    s, h = eval_swingup(*p, seeds=3)
    best.append((s, round(h, 2), [round(x, 2) for x in p]))
best.sort(key=lambda z: (-z[0], -z[1]))
for b in best[:8]: print("   succ=%d/3 hold=%.2fs  [k=%.2f kp_th=%.1f kd_th=%.1f kp_x=%.1f kd_x=%.1f cap=%.2f]" % (b[0], b[1], *b[2]))

print("\n--- ARM: authority-matched gear, workspace-limited targets ---")
ARM2 = None
import litsim.core as core
ARM2 = core.ARM.replace('gear="40"', 'gear="6"').replace('gear="20"', 'gear="3"')
from litsim.core import Scene

def eval_ik(kp, lam, seeds=6):
    errs = []; ok = 0
    for seed in range(seeds):
        sc = Scene(ARM2, "arm")
        rng = np.random.default_rng(seed)
        ang = rng.uniform(-135, 135) * math.pi / 180
        rad = rng.uniform(0.22, 0.40); z = rng.uniform(0.08, 0.34)
        tgt = np.array([rad*math.cos(ang), rad*math.sin(ang), z])
        hand = mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        mujoco.mj_forward(sc.model, sc.data)
        for i in range(4000):
            jacp = np.zeros((3, sc.model.nv)); jacr = np.zeros((3, sc.model.nv))
            mujoco.mj_jacBody(sc.model, sc.data, jacp, jacr, hand)
            err = sc.data.xpos[hand] - tgt
            J = jacp[:, :sc.model.nu]
            dq = J.T @ np.linalg.solve(J@J.T + lam*np.eye(3), err)
            sc.step(np.clip(kp*dq, -1, 1))
            if sc.data.time > 5.0: break
        e = float(np.linalg.norm(sc.data.xpos[hand] - tgt))
        errs.append(round(e, 4)); ok += e < 0.05
    return ok, errs

for kp in [2.0, 5.0, 10.0]:
    for lam in [0.02, 0.1]:
        ok, errs = eval_ik(kp, lam)
        print("   gear6  kp=%5.1f lam=%.2f  within 5cm: %d/6  errs=%s" % (kp, lam, ok, errs))
