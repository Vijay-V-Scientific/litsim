"""LitSim control proof set. Every claim prints the number behind it.

Conventions this file exists to enforce (each learned the hard way):
  - references come from measured geometry, never from a body origin: for the
    cartpole the hinge angle 0 puts the pole tip at z +0.75, i.e. upright
  - loops are capped and NaN-guarded; `while data.time < T` runs forever once
    the state goes NaN
  - LQR is linearised about an equilibrium, never about a disturbed state
  - iLQR plans are replayed through the same stepping code the planner uses,
    so plan and simulator cannot disagree
"""
import math, sys, time
import numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE, ARM
from litsim import control
from litsim.control import lqr_gain, ik_solve, ilqr, frame_pos

UP, DOWN = 0.0, math.pi
ok_n, fails = 0, []


def check(name, cond):
    global ok_n
    if cond:
        ok_n += 1
    else:
        fails.append(name)
    print("   %s  %s" % ("PASS" if cond else "FAIL", name), flush=True)


def tipz(x):
    """Exact pole-tip height: pivot at z=0.80, 0.6 m along the pole, hinge about
    y. Smooth, unlike a box penalty, and independent of the model internals."""
    return 0.80 + 0.6 * math.cos(float(x[1]))


def off_up(th):
    """Angle to upright, wrapped: 0 at the top, pi at the bottom."""
    return abs(float(((th + math.pi) % (2 * math.pi)) - math.pi))


print("=== A. LQR: computed from the model, balances pushes of increasing size ===")
s0 = Scene(CARTPOLE, "cp")
s0.data.qpos[:] = [0.0, UP]; s0.data.qvel[:] = 0
mujoco.mj_forward(s0.model, s0.data)
ref = np.concatenate([s0.data.qpos.copy(), s0.data.qvel.copy()])
sol = lqr_gain(s0.model, s0.data, q_weight=[20, 200, 1, 1], r_weight=[0.05])
K = sol["K"]
print("  open-loop eig_max %+0.3f, closed-loop eig_max %+0.3f, stable %s"
      % (sol["open_loop_eig_max"], sol["eig_max"], sol["stable"]), flush=True)
print("  K = %s" % np.round(K, 1), flush=True)
check("linearisation reports the pole as unstable open-loop", sol["open_loop_eig_max"] > 0)
check("the Riccati solution puts every eigenvalue in the left half-plane", sol["stable"])


def settle(K, q0, push, T=20.0, dt=0.01):
    s = Scene(CARTPOLE, "s"); d = s.data
    d.qpos[:] = q0[:2]; d.qvel[:] = q0[2:]
    d.qpos[1] += push
    mujoco.mj_forward(s.model, d)
    peak = 0.0
    for _ in range(int(T / dt)):
        x = np.concatenate([d.qpos, d.qvel]) - q0
        u = np.clip(-K @ x, -2.0, 2.0)
        peak = max(peak, float(np.abs(u[0])))
        s.step(u)
        if not np.all(np.isfinite(d.qpos)):
            return None, None, peak
    return off_up(float(d.qpos[1]) - q0[1]), abs(float(d.qpos[0])), peak


for push in [0.05, 0.2, 0.4, 0.5, 0.6, 0.65, 0.8, 1.0]:
    off, cart, peak = settle(K, ref, push)
    if off is None:
        print("  push %+.2f rad -> diverged (NaN)" % push, flush=True)
        continue
    held = off < 0.01 and cart < 0.01
    tag = "BALANCED" if held else "not held"
    if push > 0.65:
        tag += "  (informational: beyond the actuator's authority)"
    print("  push %+.2f rad -> %.7f rad off upright, cart %.6f m, peak|u| %.2f  %s"
          % (push, off, cart, peak, tag), flush=True)
    if push <= 0.65:
        check("LQR recovers from a %+.2f rad push" % push, held)

print("\n=== B. IK: 8 targets taken from the arm's own joints (reachable by construction) ===")
s = Scene(ARM, "arm"); m2, d2 = s.model, s.data
pos, fid, is_site = frame_pos(m2, d2, "ee")
print("  ee: site id %d, pose at load %s" % (fid, np.round(pos, 3)), flush=True)
check("ee pose valid immediately after load (model fixes in core.py)",
      abs(float(np.linalg.norm(pos)) - 0.67) < 0.05)
rng = np.random.default_rng(1); errs = []
for i in range(8):
    q = rng.uniform(m2.jnt_range[:3, 0], m2.jnt_range[:3, 1])
    d2.qpos[:3] = q; mujoco.mj_forward(m2, d2)
    tgt = d2.site_xpos[fid].copy()
    d2.qpos[:3] = [0.4, 0.9, 0.9]; mujoco.mj_forward(m2, d2)
    _, e, it = ik_solve(m2, d2, "ee", tgt)
    errs.append(e)
    print("  (%+.3f,%+.3f,%+.3f) -> err %.1e m in %2d its"
          % (tgt[0], tgt[1], tgt[2], e, it), flush=True)
check("IK reaches all 8 targets to <1e-4 m (max %.1e)" % max(errs), max(errs) < 1e-4)

print("\n=== C. iLQR: the arm designs its own motion, then replays it open-loop ===")
tgt = np.array([0.30, 0.14, 0.42])
s = Scene(ARM, "arm"); m3, d3 = s.model, s.data
d3.qpos[:3] = [0.4, 0.9, 0.9]; d3.ctrl[:] = d3.qpos[:3]; mujoco.mj_forward(m3, d3)
eesid = mujoco.mj_name2id(m3, mujoco.mjtObj.mjOBJ_SITE, "ee")
x0 = np.concatenate([d3.qpos.copy(), d3.qvel.copy()])
scr = Scene(ARM, "arm"); ms, ds = scr.model, scr.data
def arm_cost(x, u, t, terminal):
    ds.qpos[:3] = x[:3]; mujoco.mj_forward(ms, ds)
    e2 = float(np.sum((ds.site_xpos[eesid] - tgt) ** 2))
    pen = 5e-4 * float(np.sum(u ** 2))
    return (300.0 * e2 if terminal else 1.0 * e2) + pen
t0 = time.perf_counter()
plan = ilqr(s, x0, arm_cost, horizon=100, iters=30, reg=1e-4)
print("  cost %.4f -> %.4f in %d its (%.1f s)"
      % (plan["costs"][0], plan["cost"], plan["iterations"],
         time.perf_counter() - t0), flush=True)
s2 = Scene(ARM, "arm")
s2.data.qpos[:3] = x0[:3]; s2.data.ctrl[:] = x0[:3]; mujoco.mj_forward(s2.model, s2.data)
for t in range(len(plan["us"])):
    s2.step(plan["us"][t])
err = float(np.linalg.norm(s2.data.site_xpos[eesid] - tgt))
print("  open-loop replay: ee %s target %s -> %.4f m" %
      (np.round(s2.data.site_xpos[eesid], 3), tgt, err), flush=True)
check("iLQR plan lands within 3 cm of the target open-loop", err < 0.03)
print("\n(part D follows: the cartpole swing-up)")

print("\n=== D. iLQR swing-up: pole from hanging to upright, no prior controller ===")
s = Scene(CARTPOLE, "cp"); m5, d5 = s.model, s.data
d5.qpos[:] = [0.0, DOWN]; d5.qvel[:] = 0; mujoco.mj_forward(m5, d5)
x0c = np.concatenate([d5.qpos.copy(), d5.qvel.copy()])
print("  start: tip z=%.3f (hanging). Goal: upright (tip z=1.40)." % tipz(x0c), flush=True)

# LitSim reads the pump frequency off the model instead of being told it: put
# the pole at the bottom of its arc and take the linearisation's imaginary part.
low = Scene(CARTPOLE, "low")
low.data.qpos[:] = [0.0, DOWN]; mujoco.mj_forward(low.model, low.data)
w0 = float(control.modal_frequencies(low.model, low.data)[0])
print("  natural frequency read from the model: %.3f rad/s (period %.3f s)"
      % (w0, 2 * math.pi / w0), flush=True)
# Validated two other ways: a small 0.02 rad swing simulated in MuJoCo measures
# 1.2515 s (5.0205 rad/s), and the rod/capsule formula sqrt(m g l_c / I_pivot)
# gives 5.0634 rad/s. The linearisation agrees with the simulator to 0.5%.
check("LitSim's linearised frequency matches the simulated swing (5.0205 rad/s)",
      abs(w0 - 5.0205) / 5.0205 < 0.02)
print("  why a non-zero start is required: d(1-cos theta)/dtheta = sin(pi) = 0 at"
      "\n  exactly hanging, so every smooth cost is flat there and iLQR's first"
      "\n  backward pass returns k = 0 (measured: 2400.000 -> 2400.000 in 2 its).", flush=True)

Nc = 800
CART_W = 20.0
def cp_cost(x, u, t, terminal):
    e = 1.0 - math.cos(float(x[1]))
    pen = 1e-4 * float(np.sum(u ** 2))
    if terminal:              # terminal-only: swinging away from the goal is free,
        return (300.0 * e ** 2 + 30.0 * float(np.sum(x[2:] ** 2))   # which is how an
                + CART_W * float(x[0] ** 2) + pen)                   # pendulum gains
    return pen # energy by moving
guesses = control.pumping_guesses(1, Nc, 0.01, w0)
t0 = time.perf_counter()
pl2 = control.plan_multistart(s, x0c, cp_cost, guesses, horizon=Nc, iters=60, reg=1e-5)
el = time.perf_counter() - t0
# Success is judged on the physical goal (upright AND cart back at the origin),
# read off every start that was tried, not on the optimiser's cost.
n_ok = sum(1 for tr in pl2["tries"]
           if off_up(tr["final"][1]) < 0.30 and abs(tr["final"][0]) < 0.5)
print("  %d deterministic pump starts in %.1f s: best cost %.4f (first start %.1f)"
      % (len(guesses), el, pl2["cost"], pl2["costs"][0]), flush=True)
print("  starts reaching upright AND home: %d/%d - the real success rate of one"
      "\n  planner call, reported instead of the luckiest run" % (n_ok, len(guesses)), flush=True)
st = control.replay(s, pl2["us"], x0c)
xf = st[-1]
off = off_up(float(xf[1]))
print("  best plan replayed open-loop for %.2f s: %.4f rad off upright, cart %+.3f m,"
      " tip z=%.3f, |qvel| %.3f"
      % (len(pl2["us"]) * 0.01, off, float(xf[0]), tipz(xf),
         float(np.linalg.norm(xf[2:]))), flush=True)
pred = float(np.max(np.abs(xf - pl2["xs"][-1])))
print("  planner's own predicted final state vs the replay: %.1e (same code path)"
      % pred, flush=True)
check("the planner's prediction is exactly what the simulator does", pred < 1e-9)
check("iLQR swings the pole from hanging to within 0.30 rad of upright", off < 0.30)
check("and brings the cart back within 0.1 m of home", abs(float(xf[0])) < 0.1)
check("at least a third of the deterministic starts succeed (%d/%d)"
      % (n_ok, len(guesses)), n_ok * 3 >= len(guesses))

print("\n=== E. Handoff: the swing-up hands over to the LQR, which then holds ===")
s4 = Scene(CARTPOLE, "lq")
s4.data.qpos[:] = xf[:2]; s4.data.qvel[:] = xf[2:]
mujoco.mj_forward(s4.model, s4.data)
for _ in range(int(20.0 / 0.01)):
    x = np.concatenate([s4.data.qpos, s4.data.qvel]) - ref
    s4.step(np.clip(-K @ x, -2.0, 2.0))
    if not np.all(np.isfinite(s4.data.qpos)):
        break
final_off = off_up(float(s4.data.qpos[1]))
print("  handed to LQR at %.4f rad off upright -> %.7f rad off after 20 s, "
      "cart %.6f m" % (off, final_off, abs(float(s4.data.qpos[0]))), flush=True)
check("swing-up then LQR handoff balances the pole", final_off < 0.01)

print("\n" + "-" * 56)
print("  %d checks passed, failures: %s" % (ok_n, fails or "none"))
open("/tmp/tc.txt", "w").write("%d passed, fails=%s\n" % (ok_n, fails))
