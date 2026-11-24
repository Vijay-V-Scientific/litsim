"""Controllers that design themselves from the model: numeric linearisation,
LQR, damped-least-squares IK, and a small iLQR trajectory optimiser. Pure
Python + MuJoCo + numpy, so TLP can read, change and extend every line.

Why this file matters: give LitSim a robot defined as text and a fixed point,
and it computes its own stabilising gains and its own motion plans -- no GUI,
no hand-tuned numbers, no learning phase.
"""
from __future__ import annotations

import numpy as np
import mujoco


# primitives
def _set_state(model, data, q, v, u, cold=True):
    """Put the simulator in state (q, v) under command u.

    cold=True zeroes data.qacc_warmstart. MuJoCo warm-starts its contact solver
    from the previous step, which makes the same (q, v, u) cost differently
    depending on what was simulated just before. That is fine for a running
    simulation and wrong for a trajectory search or a finite-difference
    derivative, where f must be a pure function of its arguments; with a warm
    start an iLQR line search optimises a function that moves under it.
    """
    data.qpos[:] = q
    data.qvel[:] = v
    if model.nu:
        data.ctrl[:] = u
    if cold:
        data.qacc_warmstart[:] = 0.0
    mujoco.mj_forward(model, data)


def accel(model, data, q, v, u):
    """Joint accelerations at one state: the nonlinear f(q, qdot, u)."""
    _set_state(model, data, q, v, u)
    return data.qacc.copy()


def frame_pos(model, data, name):
    """World position of a site, or of a body if no site of that name exists."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid >= 0:
        return data.site_xpos[sid].copy(), sid, True
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[bid].copy(), bid, False


def _jac_frame(model, data, name, is_site):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    if is_site:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
    else:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        mujoco.mj_jacBody(model, data, jacp, jacr, bid)
    return jacp


# linearising
def linearise(model, data, eps_q=1e-6, eps_v=1e-6, eps_u=1e-4):
    """Continuous-time A, B about the state `data` currently holds. For nq==nv:

        x = [q; v],   A = [[0, I], [dq, dv]],   B = [[0], [du]]

    Derived from the model by finite differences of qacc -- no URDF export, no
    symbolic dynamics, works on any robot LitSim can load.
    """
    if int(model.nq) != int(model.nv):
        raise NotImplementedError("linearise needs nq == nv (no free joints)")
    nv, nu = int(model.nv), int(model.nu)
    q0, v0, u0 = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
    a0 = accel(model, data, q0, v0, u0)

    Aq = np.zeros((nv, nv))
    for j in range(nv):
        e = np.zeros(nv); e[j] = eps_q
        Aq[:, j] = (accel(model, data, q0 + e, v0, u0) - a0) / eps_q
    Av = np.zeros((nv, nv))
    for j in range(nv):
        e = np.zeros(nv); e[j] = eps_v
        Av[:, j] = (accel(model, data, q0, v0 + e, u0) - a0) / eps_v
    Bu = np.zeros((nv, nu))
    for j in range(nu):
        e = np.zeros(nu); e[j] = eps_u
        Bu[:, j] = (accel(model, data, q0, v0, u0 + e) - a0) / eps_u

    A = np.block([[np.zeros((nv, nv)), np.eye(nv)], [Aq, Av]])
    B = np.vstack([np.zeros((nv, nu)), Bu])
    _set_state(model, data, q0, v0, u0)
    return A, B


def lqr_gain(model, data, q_weight=None, r_weight=None):
    """Solve the continuous-time Riccati equation about `data`'s state.
    Apply as  u = u0 - K [q - q0; qvel]."""
    import scipy.linalg
    A, B = linearise(model, data)
    n, nu = A.shape[0], B.shape[1]
    Q = np.eye(n) if q_weight is None else np.diag(np.asarray(q_weight, float))
    R = np.eye(nu) if r_weight is None else np.diag(np.asarray(r_weight, float))
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return {"K": K, "A": A, "B": B,
            "eig_max": float(np.max(np.linalg.eigvals(A - B @ K).real)),
            "open_loop_eig_max": float(np.max(np.linalg.eigvals(A).real)),
            "q0": data.qpos.copy(), "u0": data.ctrl.copy(),
            "stable": bool(np.max(np.linalg.eigvals(A - B @ K).real) < 0)}


# kinematics
def ik_solve(model, data, frame: str, target, iters=300, lam=1e-3, tol=1e-6):
    """Gauss-Newton IK with backtracking. Returns (q_target, error, iters).
    Distinguishes 'target unreachable' (error stalls above tol) from
    'controller wrong' (error falls to tol)."""
    target = np.asarray(target, float)
    _, fid, is_site = frame_pos(model, data, frame)
    if fid < 0:
        raise ValueError("no frame named %r in the model" % frame)
    q = data.qpos[: model.nu].copy()
    lo = model.actuator_ctrlrange[:, 0].copy()
    hi = model.actuator_ctrlrange[:, 1].copy()
    lo[~np.isfinite(lo)] = -1e3
    hi[~np.isfinite(hi)] = 1e3

    def err_at(qq):
        _set_state(model, data, qq, np.zeros(model.nv), qq)
        pos = data.site_xpos[fid] if is_site else data.xpos[fid]
        return pos - target

    e = err_at(q)
    n = float(np.linalg.norm(e))
    for it in range(iters):
        if n < tol:
            break
        J = _jac_frame(model, data, frame, is_site)[:, : model.nu]
        dq = -np.linalg.solve(J.T @ J + lam * np.eye(model.nu), J.T @ e)
        for a in (1.0, 0.5, 0.2, 0.06, 0.02, 0.005):
            qa = np.clip(q + a * dq, lo, hi)
            na = float(np.linalg.norm(err_at(qa)))
            if na < n:
                q, e, n = qa, err_at(qa), na
                break
        else:
            break
    return q, n, it + 1


def dls_ik(model, data, frame: str, target, lam=0.05, alpha=0.1, qtar=None):
    """One damped-least-squares step -> a joint *position* target (ctrl)."""
    target = np.asarray(target, float)
    pos, fid, is_site = frame_pos(model, data, frame)
    if fid < 0:
        raise ValueError("no frame named %r in the model" % frame)
    J = _jac_frame(model, data, frame, is_site)[:, : model.nu]
    err = pos - target
    dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), -err)
    if qtar is None:
        qtar = data.qpos[: model.nu].copy()
    lo = model.actuator_ctrlrange[:, 0].copy()
    hi = model.actuator_ctrlrange[:, 1].copy()
    lo[~np.isfinite(lo)] = -1e3
    hi[~np.isfinite(hi)] = 1e3
    return np.clip(qtar + alpha * dq, lo, hi), float(np.linalg.norm(err))


# derivatives
def _jacobian(fun, x0, eps):
    x0 = np.asarray(x0, float)
    y0 = np.asarray(fun(x0), float)
    J = np.zeros((y0.size, x0.size))
    for j in range(x0.size):
        xp = x0.copy(); xp[j] += eps
        J[:, j] = (np.asarray(fun(xp), float) - y0) / eps
    return y0, J


def _gradient_hessian(fun, x0, eps):
    """Scalar function, gradient and symmetric Hessian by central differences."""
    x0 = np.asarray(x0, float)
    n = x0.size
    f0 = float(fun(x0))
    g = np.zeros(n)
    H = np.zeros((n, n))
    fp = np.empty(n)
    fm = np.empty(n)
    for i in range(n):
        xp = x0.copy(); xp[i] += eps
        xm = x0.copy(); xm[i] -= eps
        fp[i] = float(fun(xp))
        fm[i] = float(fun(xm))
        g[i] = (fp[i] - fm[i]) / (2 * eps)
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / (eps * eps)
    for i in range(n):
        for j in range(i + 1, n):
            f11 = float(fun(_bump(x0, i, j, eps, eps)))
            f1m = float(fun(_bump(x0, i, j, eps, -eps)))
            fm1 = float(fun(_bump(x0, i, j, -eps, eps)))
            fmm = float(fun(_bump(x0, i, j, -eps, -eps)))
            H[i, j] = H[j, i] = (f11 - f1m - fm1 + fmm) / (4 * eps * eps)
    return f0, g, H


def _bump(x0, i, j, di, dj):
    x = np.asarray(x0, float).copy()
    x[i] += di
    x[j] += dj
    return x


# iLQR: design a motion from the model alone
def _step(model, data, x, u, dt=None):
    """One simulator step from x = [q; v] under u, using mj_step itself so the
    plan is made with exactly the integrator the replay will use. `dt` is kept
    in the signature for callers; ilqr sets model.opt.timestep to it."""
    nv = int(model.nv)
    _set_state(model, data, x[:nv], x[nv:], u)
    mujoco.mj_step(model, data)
    return np.concatenate([data.qpos.copy(), data.qvel.copy()])


def ilqr(scene, x0, cost, horizon, dt=None, iters=25, reg=1e-4, u_init=None,
         verbose=False):
    """Gauss-Newton iLQR with Levenberg-Marquardt damping and a line search on
    the true cost, all derivatives by finite differences of the real model.

      cost(x, u, t, terminal) -> float   your objective (any Python)
      horizon                number of steps of length dt (default: model timestep)

    Controls stay inside model.actuator_ctrlrange. Returns us, xs, cost and the
    cost history, so a run can be judged rather than watched.
    """
    m, d = scene.model, scene.data
    nv, nu = int(m.nv), int(m.nu)
    nx = 2 * nv
    dt = float(m.opt.timestep) if dt is None else float(dt)
    # the plan must be rolled out with the same timestep the replay will use,
    # otherwise a plan that looks good is replayed on a different integrator
    dt_was = float(m.opt.timestep)
    m.opt.timestep = dt
    N = int(horizon)
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    lo[~np.isfinite(lo)] = -1e3
    hi[~np.isfinite(hi)] = 1e3
    x0 = np.asarray(x0, float)

    if u_init is None:
        # start from what the actuators are commanded now: for position
        # actuators ctrl IS a joint setpoint, and zeros would fight the model
        us = np.tile(np.clip(d.ctrl, lo, hi), (N, 1))
    else:
        us = np.array(u_init, float).reshape(N, nu).copy()
    us[:] = np.clip(us, lo, hi)

    def rollout(seq):
        xs = np.zeros((N + 1, nx))
        xs[0] = x0
        tot = 0.0
        for t in range(N):
            tot += float(cost(xs[t], seq[t], t, False))
            xs[t + 1] = _step(m, d, xs[t], seq[t], dt)
        tot += float(cost(xs[N], seq[N - 1], N, True))
        return xs, tot

    xs, J = rollout(us)
    costs = [J]
    lam = float(reg)
    improved = False
    stall = 0

    for it in range(iters):
        # --- derivatives along the trajectory (finite differences of the model)
        A = np.zeros((N, nx, nx))
        B = np.zeros((N, nx, nu))
        Lx = np.zeros((N, nx)); Lu = np.zeros((N, nu))
        Lxx = np.zeros((N, nx, nx)); Luu = np.zeros((N, nu, nu))
        Lux = np.zeros((N, nu, nx))
        for t in range(N):
            xt, ut = xs[t], us[t]
            _, A[t] = _jacobian(lambda z: _step(m, d, z, ut, dt), xt, 1e-5)
            _, B[t] = _jacobian(lambda z: _step(m, d, xt, z, dt), ut, 1e-4)
            _, g, H = _gradient_hessian(
                lambda z: float(cost(z[:nx], z[nx:], t, False)),
                np.concatenate([xt, ut]), 1e-5)
            Lx[t], Lu[t] = g[:nx], g[nx:]
            Lxx[t], Luu[t], Lux[t] = H[:nx, :nx], H[nx:, nx:], H[nx:, :nx]
        _, Vx, Vxx = _gradient_hessian(
            lambda z: float(cost(z, us[N - 1], N, True)), xs[N], 1e-5)

        # --- backward pass: gain schedule K[t], affine term k[t]
        K = np.zeros((N, nu, nx))
        k = np.zeros((N, nu))
        for t in range(N - 1, -1, -1):
            At, Bt = A[t], B[t]
            Qxx = Lxx[t] + At.T @ Vxx @ At
            Qux = Lux[t] + Bt.T @ Vxx @ At
            Quu = Luu[t] + Bt.T @ Vxx @ Bt + lam * np.eye(nu)
            Qx = Lx[t] + At.T @ Vx
            Qu = Lu[t] + Bt.T @ Vx
            try:
                Ki = -np.linalg.solve(Quu, Qux)
                ki = -np.linalg.solve(Quu, Qu)
            except np.linalg.LinAlgError:
                Ki = -np.linalg.lstsq(Quu, Qux, rcond=None)[0]
                ki = -np.linalg.lstsq(Quu, Qu, rcond=None)[0]
            K[t], k[t] = Ki, ki
            Vx = Qx + Qux.T @ ki
            Vxx = Qxx - Qux.T @ np.linalg.solve(Quu + lam * np.eye(nu), Qux)
            Vxx = 0.5 * (Vxx + Vxx.T)
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(k))):
            break

        # --- forward line search on the true cost ---
        improved = False
        for alpha in (1.0, 0.5, 0.2, 0.06, 0.02, 0.006):
            trial = np.empty_like(us)
            x = x0.copy()
            for t in range(N):
                trial[t] = np.clip(us[t] + alpha * (k[t] + K[t] @ (x - xs[t])), lo, hi)
                x = _step(m, d, x, trial[t], dt)
            xst, Jt = rollout(trial)
            if np.isfinite(Jt) and Jt < J - 1e-12:
                us, xs, J = trial, xst, Jt
                improved = True
                lam = max(lam * 0.33, 1e-10)
                break
            lam = min(lam * 8.0, 1e10)
        costs.append(J)
        if verbose:
            print("  ilqr %2d  cost %12.6f  lam %.1e%s"
                  % (it, J, lam, "" if improved else "  (no descent)"))
        if improved:
            stall = 0
        else:
            stall += 1
            if stall >= 3:              # keep trying with more damping a few times
                break
        if len(costs) > 2 and abs(costs[-2] - costs[-1]) < 1e-9 * max(1.0, abs(costs[0])):
            break

    m.opt.timestep = dt_was
    return {"us": us, "xs": xs, "cost": float(J),
            "costs": [round(c, 6) for c in costs],
            "iterations": len(costs) - 1,
            "converged": bool(stall == 0 and len(costs) > 1 and
                              abs(costs[-2] - costs[-1]) < 1e-6)}


def replay(scene, us, x0, dt=None):
    """Run an action sequence on a scene and return the states reached.

    This is the same code path ilqr uses to score a plan, so a plan's predicted
    trajectory and its replay agree to floating-point exactness. MuJoCo
    warm-starts its contact solver from the previous step; inside a search each
    rollout must start cold (see _set_state), and replaying through mj_step
    directly would keep the warm start, so the two would drift apart. Use this
    to replay a plan, and scene.step() to drive a live simulation.
    """
    m, d = scene.model, scene.data
    nv = int(m.nv)
    dt = float(m.opt.timestep) if dt is None else dt
    dt_was = float(m.opt.timestep)
    m.opt.timestep = dt
    x = np.asarray(x0, float).copy()
    out = [x.copy()]
    for u in us:
        x = _step(m, d, x, u, dt)
        scene.steps += 1
        if not np.all(np.isfinite(x)):
            break
        out.append(x.copy())
    m.opt.timestep = dt_was
    return np.array(out)


def modal_frequencies(model, data):
    """Small-oscillation frequencies (rad/s) at the state `data` holds, read off
    the linearisation as |imag(eig(A))|. LitSim derives the pump frequency from
    the model instead of being told it, which is the point of the library.
    At a stable equilibrium (a pendulum hanging) these come out as conjugate
    imaginary pairs; at an unstable one they are real and return 0.0."""
    A, _ = linearise(model, data)
    ev = np.linalg.eigvals(A)
    f = np.abs(np.imag(ev))
    return np.sort(f[f > 1e-6])


def pumping_guesses(nu: int, horizon: int, dt: float, w0: float,
                    amps=(0.5, 2.0), freq_scale=(0.8, 1.0, 1.3),
                    phases=(0.0, 0.5 * np.pi)):
    """A deterministic library of energy-pumping initial guesses.

    Why this is needed: at the bottom of a swing the pendulum is at a stationary
    point of every smooth angle cost, because d(1-cos theta)/dtheta = sin(theta)
    = 0 there. iLQR's first backward pass therefore returns k = 0 and the
    optimiser cannot leave, whatever the weights. A non-zero guess at about the
    natural frequency breaks the symmetry and pumps energy in, which is the
    standard physics of an underactuated swing-up. The set is deterministic, so
    a plan is reproducible run to run.
    """
    t = np.arange(horizon) * dt
    out = []
    for a in amps:
        for s in freq_scale:
            for p in phases:
                g = np.zeros((horizon, nu))
                g[:, 0] = a * np.sin(s * w0 * t + p)
                out.append(g)
    return out


def plan_multistart(scene, x0, cost, guesses, horizon: int, dt=None,
                    iters: int = 60, reg: float = 1e-5, verbose: bool = False):
    """Run ilqr from each initial guess and keep the lowest-cost plan, with the
    whole set of results attached as `tries` so the success rate is on the
    record rather than hidden behind one lucky run."""
    best, tries = None, []
    for i, g in enumerate(guesses):
        pl = ilqr(scene, x0, cost, horizon=horizon, dt=dt, iters=iters, reg=reg,
                 u_init=g)
        tries.append({"start": i, "cost": pl["cost"], "iterations": pl["iterations"],
                      "final": pl["xs"][-1].tolist()})
        if best is None or pl["cost"] < best["cost"]:
            best = pl
        if verbose:
            print("  start %2d  cost %10.3f  its %2d%s"
                  % (i, pl["cost"], pl["iterations"],
                     "  <- best" if best is pl else ""), flush=True)
    best = dict(best)
    best["tries"] = tries
    best["successes"] = sum(1 for t_ in tries if t_["cost"] < 1.0)
    return best
