"""Facts first, with NaN guards. No hand-derived geometry: scan for upright."""
import math, sys, numpy as np, mujoco
sys.path.insert(0, ".")
from litsim.core import Scene, CARTPOLE, ARM
from litsim.control import lqr_gain, ik_solve, frame_pos

OUT = []
def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s); print(s, flush=True)

sc = Scene(CARTPOLE, "cp"); m, d = sc.model, sc.data
P("nq %d nv %d nu %d | ctrlrange %s | forcerange %s | ctrllimited %s"
  % (m.nq, m.nv, m.nu, m.actuator_ctrlrange.tolist(), m.actuator_forcerange.tolist(),
     m.actuator_ctrllimited.tolist()))
P("dof_damping %s | jnt_limited %s | opt.timestep %.4f integrator %s"
  % (m.dof_damping.tolist(), m.jnt_limited.tolist(), m.opt.timestep, m.opt.integrator))

pol = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pole")
def tip(qpos1):
    d.qpos[:] = [0.0, qpos1]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    R = d.xmat[pol].reshape(3, 3)
    t = d.xpos[pol] + R @ np.array([0.0, 0.0, 0.6])
    return t.copy()

t0 = tip(0.0)
P("\npole body origin %s ; capsule tip at hinge=0 -> %s" % (np.round(d.xpos[pol], 3), np.round(t0, 3)))
best, worst = (-9, None), (9, None)
for i in range(361):
    a = math.radians(i)
    t = tip(a)
    if t[2] > best[0]: best = (t[2], a)
    if t[2] < worst[0]: worst = (t[2], a)
P("TIP HIGHEST at hinge = %.4f rad (z=%.3f)  ; lowest at %.4f rad (z=%.3f)"
  % (best[1], best[0], worst[1], worst[0]))
upright, hanging = best[1], worst[1]

# ---- LQR about the empirical upright, with a saturating cart force ----
d.qpos[:] = [0.0, upright]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
r = lqr_gain(m, d, q_weight=[20, 200, 1, 1], r_weight=[0.05])
P("\nLQR at upright: open-loop eig_max %+.3f  closed-loop eig_max %+.3f  stable %s"
  % (r["open_loop_eig_max"], r["eig_max"], r["stable"]))
P("K = %s  q0 = %s" % (np.round(r["K"], 1).tolist(), np.round(r["q0"], 4).tolist()))
K = r["K"]; qref = r["q0"].copy(); UMAX = 8.0

for push in [0.05, 0.2, 0.4, 0.6, 0.9]:
    s = Scene(CARTPOLE, "cp"); dd = s.data
    dd.qpos[:] = [0.0, upright + push]; mujoco.mj_forward(s.model, dd)
    peak = 0.0; bad = False
    for step in range(2000):                       # hard cap, no while-on-NaN
        u = -K @ np.concatenate([dd.qpos - qref, dd.qvel])
        u = np.clip(u, -UMAX, UMAX)
        peak = max(peak, abs(float(u[0])))
        s.step(u)
        if not np.all(np.isfinite(dd.qpos)):
            bad = True; break
    if bad:
        P("  push %+.2f -> DIVERGED (NaN)" % push); continue
    off = abs(((dd.qpos[1] - qref[1] + math.pi) % (2 * math.pi)) - math.pi)
    P("  push %+.2f rad -> pole %.6f rad off upright, cart %.5f m, peak|u| %.2f  %s"
      % (push, off, abs(dd.qpos[0]), peak,
         "BALANCED" if off < 0.01 and abs(dd.qpos[0]) < 0.01 else "not held"))

# ---- arm: is ee a site, and can IK hit a target inside the reachable set? ----
P("\n")
s2 = Scene(ARM, "arm"); m2, d2 = s2.model, s2.data
P("arm nq %d nv %d nu %d | actuator ctrlrange %s"
  % (m2.nq, m2.nv, m2.nu, np.round(m2.actuator_ctrlrange, 2).tolist()))
pos, fid, is_site = frame_pos(m2, d2, "ee")
P("ee found: id %d is_site %s home %s" % (fid, is_site, np.round(pos, 3)))
rng = np.random.default_rng(0)
ok = 0
for i in range(6):
    d2.qpos[:3] = [0.0, 0.7, 0.7]; mujoco.mj_forward(m2, d2)
    # target = a random pose reached by random joints, so it IS reachable
    q = rng.uniform(m2.jnt_range[:3, 0], m2.jnt_range[:3, 1])
    d2.qpos[:3] = q; mujoco.mj_forward(m2, d2)
    tgt = d2.site_xpos[fid].copy()
    d2.qpos[:3] = [0.0, 0.7, 0.7]; mujoco.mj_forward(m2, d2)
    q_sol, e, it = ik_solve(m2, d2, "ee", tgt)
    ok += e < 1e-4
    P("  reach (%+.3f,%+.3f,%+.3f) -> err %.1e in %d its  %s"
      % (tgt[0], tgt[1], tgt[2], e, it, "OK" if e < 1e-4 else "FAILED"))
P("IK: %d/6 exact" % ok)
open("/tmp/diag8.txt", "w").write("\n".join(OUT))
