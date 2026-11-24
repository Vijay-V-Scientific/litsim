"""Controllers that plan. Kept apart from tasks.py because a planner owns
state - a plan, a clock, a scratch scene - and that state must be per
environment, never shared."""
from __future__ import annotations

import math
import numpy as np
import mujoco

from . import robots
from .core import Scene


class SwingupILQR:
    """The swing-up the way LitSim actually solves it.

    iLQR plans the whole motion from the measured state; the plan is replayed
    and re-planned every `replan` seconds (receding horizon, which is what
    removes the need to be exact); and once the pole falls inside the basin of
    attraction of the balance controller, that controller - LQR, with its gain
    computed from this model's own linearisation - takes over and holds it.

    The planner runs on its own scratch scene, because ilqr rolls the state
    forward while it searches, and doing that on the task's live scene would
    teleport the robot the task is measuring.

    Proven in test_control.py: section D goes from dead hanging to 0.0106 rad
    off upright with the cart back at -0.005 m, and section E shows the handoff
    holding 0.0000000 rad for 20 s. Kept alongside the hand-written energy law
    so the difference is on the record: swept over sign and gain
    (experiments/sweep_energy.py) that law reaches cos = -0.274, 16 deg below
    horizontal, and no higher.
    """

    def __init__(self, replan: float = 1.0, plan_s: float = 5.0,
                 iters: int = 60, catch: float = 0.35, cart: float = 3000.0,
                 rail: float = 1.1, drift_tol: float = 0.3, verbose: bool = False):
        self.replan, self.plan_s = float(replan), float(plan_s)
        self.iters, self.catch, self.verbose = int(iters), float(catch), verbose
        self.cart, self.rail, self.drift_tol = float(cart), float(rail), float(drift_tol)
        self.plan, self.i, self.t_plan = None, 0, -1e9
        self._K = None
        self.last_xs, self.last_cost, self.last_pred_off = None, float("nan"), float("nan")

    def _cost(self, x, u, t, terminal):
        """Energy is only spent swinging up. The cart is constrained by a soft
        barrier, not a global penalty: a running x**2 cost punishes *using* the
        track, but the physical limit is only at the end (the task terminates at
        |cart| > 1.8 m). A plan that swings 3.2 m is not bad in itself, it is
        bad because it has already terminated. A one-sided barrier reproduces
        that: free inside +-rail, quadratic in the overshoot outside. Scanning
        the weight (experiments/diag_barrier.py) gives 5/5 plans that reach
        upright AND stay inside the rail, against 3/5 for the global penalty -
        the extra plans roam the track, which they are allowed to."""
        e = 1.0 - math.cos(float(x[1]))
        over = abs(float(x[0])) - self.rail
        bar = self.cart * over * over if over > 0.0 else 0.0
        pen = 1e-4 * float(np.sum(u ** 2)) + bar
        if terminal:
            return (300.0 * e ** 2 + 30.0 * float(np.sum(x[2:] ** 2))
                    + 20.0 * float(x[0] ** 2) + pen)
        return pen

    def _setup(self, task):
        """Derive everything from the model: the catch gain from the upright
        linearisation, the pump frequency from the hanging one, and the actuator
        limits so no command is ever issued outside them."""
        if self._K is not None:
            return
        from . import control
        m = task.scene.model
        cr = np.asarray(m.actuator_ctrlrange, float)
        self.clip = cr if np.isfinite(cr).all() else None

        up = Scene(robots.LIBRARY[task.robot], "up")
        up.data.qpos[:] = 0.0
        up.data.qvel[:] = 0.0
        mujoco.mj_forward(up.model, up.data)
        sol = control.lqr_gain(up.model, up.data, q_weight=[20, 200, 1, 1],
                               r_weight=[0.05])
        # lqr_gain returns q0 = qpos only; the gain acts on the full state
        # x - ref = [q - q0 ; qvel], so the reference velocity is zero at the
        # equilibrium. Build the [q|qvel] reference here, length 2*nv.
        self._K = sol["K"]
        self._ref = np.concatenate([sol["q0"], np.zeros(int(up.model.nv))])

        low = Scene(robots.LIBRARY[task.robot], "low")
        low.data.qpos[:] = 0.0
        low.data.qpos[1] = math.pi
        mujoco.mj_forward(low.model, low.data)
        self._w0 = float(control.modal_frequencies(low.model, low.data)[0])
        self.scratch = Scene(robots.LIBRARY[task.robot], "planner")

    def _bounded(self, u):
        if self.clip is None:
            return u
        lo, hi = self.clip[:, 0], self.clip[:, 1]
        return np.clip(u, lo, hi)

    def __call__(self, task) -> np.ndarray:
        from . import control
        self._setup(task)
        m, d = task.scene.model, task.scene.data
        nu, dt = int(m.nu), float(m.opt.timestep)
        th = float(d.qpos[1])
        off = abs(float(((th + math.pi) % (2 * math.pi)) - math.pi))

        if off < self.catch:                 # inside the basin: balance it
            x = np.concatenate([d.qpos, d.qvel]) - self._ref
            return self._bounded(-self._K @ x)

        x0 = np.concatenate([d.qpos, d.qvel])
        H = int(self.plan_s / dt)
        if self.plan is None:
            need = True
        elif self.i >= len(self.plan):
            need = True
        elif self.drift_tol is not None and task.t - self.t_plan >= self.replan:
            # receding-horizon mode: replan only if the live state has drifted
            # from the plan by more than the tolerance (re-plan from cold,
            # never warm-started - see _plan)
            need = float(np.linalg.norm(x0 - self.last_xs[self.i])) > self.drift_tol
        else:
            need = False
        if need:
            self._plan(x0, nu, H, dt)
            self.i, self.t_plan = 0, task.t
        u = np.asarray(self.plan[self.i], dtype=float)
        self.i += 1
        return u

    def _plan(self, x0, nu, H, dt):
        """Plan with the full multistart from the cold sinusoidal guesses.

        Deliberately never warm-started from the previous plan's tail. For a
        resonant pump the action is phase-critical: shifting it by a second is
        a quarter-period out of step with the swing, and iLQR re-optimising
        from that shifted guess falls into a bad local minimum - in the live
        loop it produced predicted goals 0.9 to 2.6 rad off and costs up to
        6.5e4, while a cold multistart from the library guesses reaches 0.0002
        rad (experiments/diag_swing.py). Open-loop replay of that cold plan is
        exact because the planner scores plans with the same _step the
        simulation runs, so the only reason to plan again is real drift.
        """
        from . import control
        plan = control.plan_multistart(
            self.scratch, x0, self._cost,
            control.pumping_guesses(nu, H, dt, self._w0),
            horizon=H, dt=dt, iters=self.iters, reg=1e-5,
            verbose=self.verbose)
        self.plan, self.last_xs = plan["us"], plan["xs"]
        self.last_cost = float(plan["cost"])
        self.last_pred_off = abs(float(((float(plan["xs"][-1][1])
            + math.pi) % (2 * math.pi)) - math.pi))
