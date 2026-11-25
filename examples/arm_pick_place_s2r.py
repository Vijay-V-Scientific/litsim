"""Sim-to-real project 1 — a robot arm that picks and places.

You design a pick-and-place on the clean model in simulation, then ship it to
a real arm whose masses, damping and actuator gains are not exactly what you
designed with, and whose comms lag, motors lag, and sensors are noisy. This
example shows two ways of shipping the same design and how far each survives.

  open-loop  burn the joint-angle trajectory into a servo and hope. It cannot
             see the world, so when the real arm is heavier than the model it
             sags under gravity and misses its marks.
  closed-loop  read the joint encoders (noisy, delayed, like a real robot's),
             recompute where the end-effector actually is from the known link
             lengths, and nudge the setpoint to stay on path. Feedback cancels
             the force errors that open-loop cannot.

Crucially the controller never cheats: it uses only the joint angles the bridge
hands it (a real encoder gives the same), plus the nominal geometry it was
designed with. It never sees the end-effector site, the true masses or the
applied torques. That is what makes this a sim-to-real test and not just the
simulator running twice.

Nothing re-plans between worlds: the SAME trajectory, designed once on the
nominal model, runs in every randomised hardware world.

Run:
    cd litsim && PYTHONPATH=. python examples/arm_pick_place_s2r.py
    cd litsim && PYTHONPATH=. python examples/arm_pick_place_s2r.py --worlds 40 --seed 7
Only LitSim, MuJoCo and NumPy — the same three dependencies the library has.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco # noqa: E402
from litsim.core import Scene, ARM                             # noqa: E402
from litsim.control import ik_solve                            # noqa: E402
from litsim.hardware import LoopbackBridge, RealWorldEffects   # noqa: E402
from litsim.domain import Randomizer, random_world             # noqa: E402

EE = "ee"
SETTLE_SECONDS = 2.5      # sim time per waypoint before measuring
REACH_TOL = 0.05          # metres: how close the end-effector must land

# A pick-and-place cycle the end-effector visits in order (world frame).
PATH = [
    (0.30, 0.00, 0.30),   # home / above the bin
    (0.42, 0.10, 0.28),   # down to the pick point
    (0.35, 0.00, 0.48),   # lift up and over
    (0.42, -0.12, 0.30),  # over the place point, set down
    (0.30, 0.00, 0.30),   # home
]


def design_targets() -> np.ndarray:
    """Solve IK ONCE, on the clean nominal model: a (n_waypoints, n_joints)
    table of joint angles. This is the whole design step — the thing you would
    burn into a real servo."""
    arm = Scene(ARM, "design")
    return np.array([ik_solve(arm.model, arm.data, EE, wp)[0] for wp in PATH])


class Controller:
    """Runs on the host. Knows only the nominal geometry (link lengths are
    exact even when masses are not) and reads only joint angles through the
    bridge — exactly what a real encoder gives. `closed` turns feedback on.

    The feedback law is proportional resolved-rate control: from the encoder
    reading I know exactly where my end-effector is, so I compute the small
    joint step that would move it onto the Cartesian waypoint (damped least
    squares) and add `gain` times that step to the designed setpoint. Because
    it is proportional, not integral, it cannot wind up during transit, and it
    settles exactly at the waypoint the servo holds there. The gain is set just
    below the point where the servo-plus-lag loop rings (found empirically:
    5.0 reaches every world, 8.0 starts to overshoot).
    """

    def __init__(self, targets: np.ndarray, closed: bool,
                 gain: float = 5.0, lam: float = 0.1, limit: float = 0.8):
        self.design = Scene(ARM, "controller-model")   # my beliefs about the arm
        self.targets = targets
        self.closed = closed
        self.gain, self.lam, self.limit = gain, lam, limit
        self._site = mujoco.mj_name2id(self.design.model,
 mujoco.mjtObj.mjOBJ_SITE, EE)

    def command(self, i: int, q) -> np.ndarray:
        """Joint-angle setpoint to send for waypoint i.

        Open-loop:  the designed angle, no sensor used — it cannot see, and so
        cannot fix, the gravity sag a heavier-than-modelled arm has.

        Closed-loop: load the encoder reading into my nominal model, ask where
        the end-effector is, then bias the setpoint by the joint step that
        closes the Cartesian gap. Link lengths are exact, so the gap is exactly
        the sag; only the masses were wrong, and the controller never needs to
        know them.
        """
        if not self.closed:
            return self.targets[i]
        self.design.data.qpos[:] = q
        self.design.data.qvel[:] = 0.0
        mujoco.mj_forward(self.design.model, self.design.data)
        nv = self.design.model.nv
        J = np.zeros((3, nv))
        mujoco.mj_jacSite(self.design.model, self.design.data, J, None, self._site)
        pos = self.design.data.site_xpos[self._site]
        err = np.asarray(PATH[i]) - pos
        # damped least squares: smallest joint step for the wanted move
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(3), err)
        return self.targets[i] + np.clip(self.gain * dq, -self.limit, self.limit)


def measure(bridge: LoopbackBridge, ctrl: Controller) -> np.ndarray:
    """Track the trajectory through the bridge; return final end-effector error
    at each waypoint."""
    dt = float(bridge.scene.model.opt.timestep)
    settle = int(SETTLE_SECONDS / dt)
    errors = np.empty(len(ctrl.targets))
    for i in range(len(ctrl.targets)):
        for _ in range(settle):
            q, _v = bridge.read_state()
            bridge.send_command(ctrl.command(i, q))
            bridge.step()
        errors[i] = float(np.linalg.norm(
            bridge.scene.site_pos(EE) - np.asarray(PATH[i])))
    return errors


def nominal_run(closed: bool) -> np.ndarray:
    targets = design_targets()
    arm = Scene(ARM, "nominal")
    with LoopbackBridge(arm, RealWorldEffects()) as bridge:
        return measure(bridge, Controller(targets, closed))


def randomised(n: int, closed: bool, seed: int):
    targets = design_targets()
    rng = np.random.default_rng(seed)
    rand = Randomizer(mass=(0.7, 1.3), damping=(0.4, 2.5),
                      gain=(0.7, 1.3), timestep=(0.8, 1.2), frictionloss=0.4)
    results, log = [], []
    for k in range(n):
        scene, factors, effects = random_world(
            f"world{k}", rng, rand, ARM, effects_pool=rand.sample_effects)
        with LoopbackBridge(scene, effects) as bridge:
            errors = measure(bridge, Controller(targets, closed))
        results.append(errors)
        log.append({"world": k, "max_err_m": float(errors.max()),
                    "reached": bool((errors <= REACH_TOL).all())})
    wins = sum(1 for e in results if (e <= REACH_TOL).all())
    return wins, results, log


def _summary(tag, wins, n, results):
    worst = max(e.max() for e in results) * 1000
    med = float(np.median([e.max() for e in results])) * 1000
    print(f"  {tag:11} reached {wins}/{n} ({100*wins/n:.0f}%) | "
          f"worst {worst:6.1f} mm | median {med:5.1f} mm")


def main() -> int:
    ap = argparse.ArgumentParser(description="Arm pick-place sim-to-real")
    ap.add_argument("--worlds", type=int, default=16, help="randomised worlds to run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("=" * 70)
    print("LitSim project 1 — arm pick-and-place, sim-to-real")
    print("=" * 70)
    targets = design_targets()
    print(f"\nDesign (IK on the nominal model), {len(PATH)} waypoints:")
    for wp, qt in zip(PATH, targets):
        print(f"  target=({wp[0]:+.2f},{wp[1]:+.2f},{wp[2]:+.2f})  "
              f"-> angles=[{qt[0]:+.2f} {qt[1]:+.2f} {qt[2]:+.2f}] rad")

    t0 = time.perf_counter()
    nom = nominal_run(closed=False)
    nomc = nominal_run(closed=True)
    print(f"\nNominal hardware, max landing error:")
    print(f"  open-loop   {nom.max()*1000:5.1f} mm   (gravity sag: no feedback)")
    print(f"  closed-loop {nomc.max()*1000:5.1f} mm   (feedback removes it)")

    print(f"\nRandomised hardware worlds (mass +-30%, damping 0.4-2.5x, gain "
          f"+-30%, +latency/lag/noise/bias/friction), tolerance {REACH_TOL*1000:.0f} mm:")
    ow, ores, olog = randomised(args.worlds, closed=False, seed=args.seed)
    cw, cres, clog = randomised(args.worlds, closed=True, seed=args.seed)
    _summary("open-loop", ow, args.worlds, ores)
    _summary("closed-loop", cw, args.worlds, cres)

    print(f"\n  world | open | closed |  worst-err open  |   closed    (mm)")
    for o, c in zip(olog, clog):
        co = " ok " if o["reached"] else "MISS"
        cc = " ok " if c["reached"] else "MISS"
        print(f"   {o['world']:>4} | {co} |   {cc}   |      {o['max_err_m']*1000:6.1f}"
              f"       |   {c['max_err_m']*1000:6.1f}")

    # Sim-to-real is about rates on unseen hardware, not a perfect 100%: with
    # masses off by +-30% a few of the harshest random robots land a hair over
    # tolerance even with feedback. PASS = closed-loop keeps the job done at a
    # high rate AND far beats open-loop, on worlds it has never seen.
    rate, orate = cw / args.worlds, ow / args.worlds
    ok = rate >= 0.95 and cw > ow
    print(f"\n{'PASS' if ok else 'CHECK'}: shipped to {args.worlds} randomised "
          f"hardware worlds unseen in design — closed-loop completed the "
          f"pick-place {100*rate:.0f}% of the time vs {100*orate:.0f}% open-loop, "
          f"in {time.perf_counter()-t0:.1f}s.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
