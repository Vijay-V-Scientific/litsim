"""Sim-to-real project 3 — plan around an obstacle, then run it on real hardware.

The two previous projects designed a motion and executed it. This one adds the
planner: an obstacle stands in the arm's workspace, so a straight move in joint
space would sweep the forearm through it. We plan a collision-free route with a
sampling planner (a Rapidly-exploring Random Tree in joint space), ONCE, on the
clean model — the design step you would do at the desk. Then we ship that same
route to randomised hardware and ask how well each control law follows it.

  open-loop   burn the planned joint angles straight into the servos. It is
              "correct" for the model it was planned on, but a heavier real arm
              sags under gravity, so it no longer follows the route it was given
              and can even dip into the obstacle the planner avoided.
  closed-loop read the joint encoders (as a real robot does), recompute where
              the end-effector actually is from the known link lengths, and bias
              each setpoint to pull it back onto the planned Cartesian route.
              Feedback cancels the gravity sag that breaks the open-loop plan.

The controller never sees the obstacle, the true masses or the simulator's
answer for the end-effector: it reads only encoder angles and holds the route it
was designed to hold. That is what makes this sim-to-real and not the planner
being lucky twice.

Only LitSim, MuJoCo and NumPy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
from litsim.core import Scene, ARM  # noqa: E402
from litsim.control import ik_solve  # noqa: E402
from litsim.planners import JointSpaceRRT, SceneCollision  # noqa: E402
from litsim.hardware import LoopbackBridge, RealWorldEffects  # noqa: E402
from litsim.domain import Randomizer, random_world  # noqa: E402

EE = "ee"
CHAIN = ("link1", "link2", "link3")
SETTLE_SECONDS = 1.5          # sim time held at each planned waypoint
REACH_TOL = 0.05              # metres, end-effector must land within this

# Two reachable points on opposite sides of a solid block in the workspace.
START_EE = (0.40, 0.15, 0.33)
GOAL_EE = (0.40, -0.15, 0.33)
OBSTACLE = ((0.30, -0.06, 0.24), (0.50, 0.06, 0.40))
MARGIN = 0.035                # link radius allowance for collision


def arm(name):
    return Scene(ARM, name)


def solve(target):
    """Inverse kinematics on a fresh clean model -> joint angles."""
    sc = arm("ik")
    return ik_solve(sc.model, sc.data, EE, target)[0]


def straight_hits(q_start, q_goal):
    """How many samples of the naive straight joint move are in collision."""
    collide = SceneCollision(arm("straight"), [OBSTACLE], CHAIN, EE, MARGIN)
    hits = sum(1 for t in np.linspace(0, 1, 40)
               if collide(q_start + (q_goal - q_start) * t))
    return hits


def design_path():
    """The design step: plan a collision-free joint route on the clean model.
    Returns (joint_path, cart_path) — the angles to command and, for each, the
    nominal end-effector position that route passes through."""
    q0, qg = solve(START_EE), solve(GOAL_EE)
    bounds = arm("bounds").model.jnt_range.copy()
    collide = SceneCollision(arm("plan"), [OBSTACLE], CHAIN, EE, MARGIN)
    rrt = JointSpaceRRT(bounds, collide, step=0.3, goal_bias=0.15,
                        max_iter=8000, seg_samples=8, seed=2)
    jpath = rrt.plan(q0, qg)
    if jpath is None:
        raise SystemExit("RRT found no collision-free path")
    cart = arm("cart")
    cart_path = []
    for q in jpath:
        cart.data.qpos[:] = q
        mujoco.mj_forward(cart.model, cart.data)
        cart_path.append(cart.site_pos(EE).copy())
    return jpath, np.array(cart_path)


class Checker:
    """Read-only: is the live arm intersecting the obstacle right now? Uses the
    same skeleton + box as the planner, but never moves the robot."""

    def __init__(self):
        m = arm("ids").model
        self.body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
                     for n in CHAIN]
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, EE)
        self.lo = np.asarray(OBSTACLE[0]) - MARGIN
        self.hi = np.asarray(OBSTACLE[1]) + MARGIN

    def hit(self, scene):
        d = scene.data
        pts = [d.xpos[b] for b in self.body] + [d.site_xpos[self.site]]
        seg = np.concatenate([np.linspace(pts[k], pts[k + 1], 6)
                              for k in range(len(pts) - 1)])
        inside = np.all(seg >= self.lo, 1) & np.all(seg <= self.hi, 1)
        return bool(inside.any())


CHECK = Checker()


class Controller:
    """Host-side. Knows the nominal geometry (link lengths are exact even when
    the masses are wrong) and reads only joint angles through the bridge.
    `closed` turns on proportional resolved-rate feedback (same law as project 1,
    L183): from the encoder I know where the end-effector is, so I add the small
    joint step that would put it back on the planned Cartesian point."""

    def __init__(self, jpath, cart, closed, gain=5.0, lam=0.1, limit=0.8):
        self.design = arm("ctrl")
        self.jpath, self.cart, self.closed = jpath, cart, closed
        self.gain, self.lam, self.limit = gain, lam, limit
        self._site = mujoco.mj_name2id(self.design.model,
 mujoco.mjtObj.mjOBJ_SITE, EE)

    def command(self, i, q):
        if not self.closed:
            return self.jpath[i]
        self.design.data.qpos[:] = q
        self.design.data.qvel[:] = 0.0
        mujoco.mj_forward(self.design.model, self.design.data)
        J = np.zeros((3, self.design.model.nv))
        mujoco.mj_jacSite(self.design.model, self.design.data, J, None, self._site)
        err = self.cart[i] - self.design.data.site_xpos[self._site]
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(3), err)
        return self.jpath[i] + np.clip(self.gain * dq, -self.limit, self.limit)


def measure(bridge, ctrl):
    """Follow the route through the bridge; return per-waypoint end-effector
    error and the number of steps the settled arm sat inside the obstacle."""
    dt = float(bridge.scene.model.opt.timestep)
    settle = int(SETTLE_SECONDS / dt)
    errors = np.empty(len(ctrl.jpath))
    collisions = 0
    for i in range(len(ctrl.jpath)):
        for _ in range(settle):
            q, _v = bridge.read_state()
            bridge.send_command(ctrl.command(i, q))
            bridge.step()
            if CHECK.hit(bridge.scene):
                collisions += 1
        errors[i] = float(np.linalg.norm(
            bridge.scene.site_pos(EE) - ctrl.cart[i]))
    return errors, collisions


def nominal(jpath, cart, closed):
    a = arm("nominal")
    with LoopbackBridge(a, RealWorldEffects()) as bridge:
        return measure(bridge, Controller(jpath, cart, closed))


def run(n, closed, seed, jpath, cart):
    rng = np.random.default_rng(seed)
    rand = Randomizer(mass=(0.7, 1.3), damping=(0.4, 2.5),
                      gain=(0.7, 1.3), timestep=(0.8, 1.2), frictionloss=0.4)
    errs, colls, log = [], [], []
    for k in range(n):
        scene, _fac, eff = random_world(f"world{k}", rng, rand, ARM,
 effects_pool=rand.sample_effects)
        with LoopbackBridge(scene, eff) as bridge:
            e, c = measure(bridge, Controller(jpath, cart, closed))
        errs.append(e)
        colls.append(c)
        log.append({"world": k, "final_err_m": float(e[-1]),
                    "reached": bool(e[-1] <= REACH_TOL),
                    "collisions": int(c)})
    wins = sum(1 for e in errs if e[-1] <= REACH_TOL)
    return wins, sum(colls), errs, log


def main():
    ap = argparse.ArgumentParser(description="Arm RRT sim-to-real")
    ap.add_argument("--worlds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("=" * 72)
    print("LitSim project 3 — plan around an obstacle, execute on real hardware")
    print("=" * 72)

    jpath, cart = design_path()
    q0, qg = jpath[0], jpath[-1]
    print(f"\nObstacle box: {OBSTACLE[0]} .. {OBSTACLE[1]}")
    print(f"start EE=({START_EE[0]:+.2f},{START_EE[1]:+.2f},{START_EE[2]:+.2f})"
          f"   goal EE=({GOAL_EE[0]:+.2f},{GOAL_EE[1]:+.2f},{GOAL_EE[2]:+.2f})")
    print(f"straight joint move hits the obstacle at "
          f"{straight_hits(q0, qg)}/39 samples")
    print(f"RRT detour: {len(jpath)} collision-free waypoints, "
          f"max joint step {max(np.linalg.norm(np.diff(jpath,axis=0),axis=1)):.2f} rad")

    no, _ = nominal(jpath, cart, False)
    nc, _ = nominal(jpath, cart, True)
    print(f"\nNominal hardware, max route error:")
    print(f"  open-loop   {no.max()*1000:5.1f} mm")
    print(f"  closed-loop {nc.max()*1000:5.1f} mm")

    print(f"\nRandomised hardware worlds (mass +-30%, damping 0.4-2.5x, gain "
          f"+-30%, +latency/lag/noise/bias/friction), goal tolerance "
          f"{REACH_TOL*1000:.0f} mm:")
    t0 = time.perf_counter()
    ow, oc, _oe, olog = run(args.worlds, False, args.seed, jpath, cart)
    cw, cc, _ce, clog = run(args.worlds, True, args.seed, jpath, cart)

    print(f"  {'mode':11} reached goal | worst final | obstacle hits")
    print(f"  {'open-loop':11} {ow:>2}/{args.worlds}        "
          f"{max(r['final_err_m'] for r in olog)*1000:5.1f} mm  | {oc:>5}")
    print(f"  {'closed-loop':11} {cw:>2}/{args.worlds}        "
          f"{max(r['final_err_m'] for r in clog)*1000:5.1f} mm  | {cc:>5}")

    print(f"\n  world | open final | closed final | hits open/closed")
    for o, c in zip(olog, clog):
        oc_ = " ok " if o["reached"] else "MISS"
        cc_ = " ok " if c["reached"] else "MISS"
        print(f"    {o['world']:>2}  | {o['final_err_m']*1000:7.1f} mm  | "
              f"{c['final_err_m']*1000:9.1f} mm  | {o['collisions']:>5}/{c['collisions']:<5}"
              f"   {oc_} -> {cc_}")
    print(f"\n  ({time.perf_counter()-t0:.1f}s, {args.worlds} worlds x2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
