"""Tasks: a goal, a controller, a success test, metrics. This is what makes
LitSim a product rather than an engine — and TLP can write all three in Python.

A Task is used like a gym env:

    import litsim
    env = litsim.make("cartpole-swingup", controller="energy")
    obs = env.reset()
    while not env.done:
        obs = env.step()
    print(env.report())
"""
from __future__ import annotations

import math
import numpy as np
import mujoco

from . import robots
from .core import Scene
from .planners import SwingupILQR


class Task:
    name = "task"
    robot = "cartpole"
    horizon = 10.0            # seconds of simulated time
    success = "reach the goal and hold it"
    doc = ""

    def __init__(self, seed: int = 0, controller=None, scene: Scene | None = None):
        self.scene = scene or robots.load(self.robot)
        self.rng = np.random.default_rng(seed)
        # a controller given as a class is built per env, so planner
        # state (a plan, a clock, a scratch scene) is never shared
        self.controller = controller() if isinstance(controller, type) else controller
        self.done = False
        self.t = 0.0
        self.reset()

    # -- to be filled in by a subclass-----
    def observe(self) -> dict:
        raise NotImplementedError

    def reward(self) -> float:
        raise NotImplementedError

    def terminated(self) -> bool:
        return False

    # -- gym-style drive---
    def reset(self) -> dict:
        mujoco.mj_resetData(self.scene.model, self.scene.data)
        self._initialise()
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.done = False
        self.t = 0.0
        self._rew = 0.0
        return self.observe()

    def _initialise(self):
        pass

    def step(self, action=None) -> dict:
        if action is None and self.controller is not None:
            action = self.controller(self)
        self.scene.step(action)
        self.t = self.scene.data.time
        self._rew += self.reward() * self.scene.model.opt.timestep
        self.done = self.t >= self.horizon or self.terminated()
        return self.observe()

    def run(self, max_steps: int = 10_000_000) -> dict:
        self.reset()
        n = 0
        while not self.done and n < max_steps:
            self.step()
            n += 1
        return self.report()

    def report(self) -> dict:
        return {
            "task": self.name,
            "robot": self.robot,
            "sim_seconds": round(self.t, 3),
            "mujoco_steps": self.scene.steps,
            "reward": round(self._rew, 3),
            "success": bool(self.successful()),
            "detail": self.successful(True),
        }

    def successful(self, detail: bool = False):
        return None

    # -- controller helpers (TLP writes controllers using these) ----------
    @property
    def q(self):
        return self.scene.data.qpos

    @property
    def qd(self):
        return self.scene.data.qvel

    @property
    def dt(self):
        return self.scene.model.opt.timestep


class CartpoleSwingUp(Task):
    """Classic: kick the pole up from hanging and balance it. Success = pole
    within 12 degrees of vertical for the final second."""
    name = "cartpole-swingup"
    robot = "cartpole"
    horizon = 8.0
    success = "pole upright (±12°) held for the last 1.0 s"
    doc = "Energy-shaping swing-up then PD balance — the standard undergraduate controller."

    def _initialise(self):
        # start hanging straight down (hinge angle pi), a little noise
        self.scene.data.qpos[1] = math.pi + self.rng.uniform(-0.05, 0.05)
        self.scene.data.qvel[:] = self.rng.uniform(-0.2, 0.2, size=self.scene.model.nv)
        self._hold = 0.0

    def observe(self):
        return {"pole_angle": float(self.q[1]), "cart_x": float(self.q[0]),
                "pole_rate": float(self.qd[1]), "cart_v": float(self.qd[0])}

    def reward(self):
        return max(0.0, math.cos(float(self.q[1])))

    def terminated(self):
        return abs(float(self.q[0])) > 1.8

    def successful(self, detail: bool = False):
        up = abs(float(self.q[1])) < math.radians(12)
        if detail:
            return {"pole_angle_deg": round(math.degrees(float(self.q[1])), 2),
                    "cart_x": round(float(self.q[0]), 3), "up_now": bool(up)}
        return up and self._hold >= 1.0

    def step(self, action=None):
        out = super().step(action)
        up = abs(float(self.q[1])) < math.radians(12) and abs(float(self.q[0])) < 0.5
        self._hold = self._hold + self.dt if up else 0.0
        return out


class ArmReach(Task):
    """Move the hand to a target point. Success = within 5 cm for 0.5 s.
    Solved with a damped least-squares Jacobian controller — real robotics."""
    name = "arm-reach"
    robot = "arm"
    horizon = 6.0
    success = "hand within 5 cm of target, held 0.5 s"
    doc = "3-link arm to a random target; damped least-squares IK."

    def _initialise(self):
        # The target is taken from the arm's own joints, so it is reachable by
        # construction: an unreachability failure and a controller failure are
        # then two different, diagnosable things.
        m, d = self.scene.model, self.scene.data
        q = self.rng.uniform(m.jnt_range[: m.nu, 0], m.jnt_range[: m.nu, 1])
        d.qpos[: m.nu] = q
        mujoco.mj_forward(m, d)
        self.target = d.site_xpos[self._ee_id()].copy()
        d.qpos[: m.nu] = 0.0
        self._hold = 0.0
        self._derr = []
        self._q_ref = None        # the controller's integrator starts fresh

    def _ee_id(self) -> int:
        """The end-effector is a site, not a body. mj_name2id returns -1 when a
        name is missing, and NumPy happily reads xpos[-1] as the last body, so
        the lookup has to be checked or a typo shows up as a wrong number
        instead of an error."""
        sid = mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        if sid < 0:
            raise KeyError("model has no site named 'ee'")
        return sid

    def observe(self):
        return {"joint_pos": self.q.tolist(), "target": self.target.tolist(),
                "hand_error_m": self._err()}

    def reward(self):
        return max(0.0, 1.0 - 2.0 * self._err())

    def _err(self) -> float:
        return float(np.linalg.norm(self.scene.data.site_xpos[self._ee_id()]
 - self.target))

    def terminated(self):
        return False

    def successful(self, detail: bool = False):
        ok = self._err() < 0.05
        if detail:
            return {"hand_error_m": round(self._err(), 4), "target": [round(float(x), 3) for x in self.target],
                    "held_s": round(self._hold, 2)}
        return self._hold >= 0.5

    def step(self, action=None):
        out = super().step(action)
        self._hold = self._hold + self.dt if self._err() < 0.05 else 0.0
        return out


TASKS = {t.name: t for t in (CartpoleSwingUp, ArmReach)}


# ---------- controllers: plain Python functions task -> action ----------
def energy_swingup(task: Task) -> np.ndarray:
    """Swing up by pumping energy, then PD balance near the top."""
    th, thd = float(task.q[1]), float(task.qd[1])
    x, xd = float(task.q[0]), float(task.qd[0])
    E = 0.5 * thd * thd + (math.cos(th) - 1.0)          # energy above hanging rest
    u = -12.0 * E * thd * math.cos(th)                  # pump
    if abs(th) < 0.6: # near top: balance
        u = 40.0 * th + 8.0 * thd + 10.0 * x + 4.0 * xd
    return np.array([np.clip(u, -60, 60) / 10.0])


def damped_ls_ik(task: Task, kp: float = 8.0, lam: float = 0.05) -> np.ndarray:
    """Damped least-squares inverse kinematics for the ArmReach task, tracking
    the 'ee' site (mj_jacSite). The arm is position-actuated, so the action is
    a joint-position target, not a force: hold the last target between updates."""
    m, d = task.scene.model, task.scene.data
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, task._ee_id())
    err = task.target - d.site_xpos[task._ee_id()]
    J = jacp[:, : m.nu]
    dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err)
    if getattr(task, "_q_ref", None) is None:
        task._q_ref = d.qpos[: m.nu].copy()
    task._q_ref = np.clip(task._q_ref + kp * m.opt.timestep * dq,
                          m.jnt_range[: m.nu, 0], m.jnt_range[: m.nu, 1])
    return task._q_ref.copy()


CONTROLLERS = {"energy": energy_swingup, "ik": damped_ls_ik,
               "ilqr": SwingupILQR}
CONTROLLERS[CartpoleSwingUp.name] = SwingupILQR
CONTROLLERS[ArmReach.name] = damped_ls_ik


def make(name: str, controller: str | None = "default", seed: int = 0, **kw) -> Task:
    """env = litsim.make('arm-reach', seed=3)"""
    if name not in TASKS:
        raise KeyError(f"unknown task '{name}'. Tasks: {sorted(TASKS)}")
    cls = TASKS[name]
    ctrl = CONTROLLERS.get(name if controller in (None, "default") else controller)
    return cls(seed=seed, controller=ctrl, **kw)
