"""Sim-to-real on a SECOND real industrial arm: the Franka Emika Panda.

This is the same LitSim sim-to-real argument as the UR5e example — designed on
a nominal model, shipped to unseen hardware with heavier links, motor lag and
noisy delayed encoders — run on a completely different robot, out of the box.
The point is generalisation: one method, two real arms, no robot-specific
tuning. Where the UR5e exposes a named tool site, the Panda has none, so here
LitSim resolves the hand by *body* (mj_jacBody) instead, and holds the
tendon-driven gripper fixed while the 7-DOF arm reaches.

Design and control are the LitSim resolved-rate law with PD damping and a
windup-clamped integral (identical to the UR5e controller). The controller
sees only encoder joint angles + the nominal geometry; it never sees the true
masses, the randomised arm's hand, or the applied torques.

Run:
    cd litsim && MUJOCO_GL=egl PYTHONPATH=. python -u examples/franka_pick_place_s2r.py
    ... franka_pick_place_s2r.py --worlds 24 --seed 7
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco_menagerie as mm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from litsim.hardware import LoopbackBridge, RealWorldEffects   # noqa: E402
from litsim.domain import Randomizer                            # noqa: E402

MODEL = "franka_emika_panda"
HAND = "hand"                   # the Panda's end-effector body (no named site)
ARM = 7                         # arm DOF; the 8th actuator is the gripper
GRIPPER = 0.0                   # hold the (zero-gain) gripper fixed
SETTLE_SECONDS = 1.5
REACH_TOL = 0.02                # 2 cm, same bar the UR5e claim uses

# Joint configurations for the 7-DOF arm (radians), all inside the joint
# limits: a small pick-place cycle. Their hand positions come from FK on the
# nominal model and become the Cartesian task.
JOINT_WPTS = [
    [0.00, -0.785,  0.00, -2.356,  0.00, 1.571,  0.785],   # ready
    [0.30, -0.600,  0.10, -2.100,  0.10, 1.450,  0.600],   # out to the pick
    [0.10, -0.950,  0.05, -2.500,  0.00, 1.650,  0.900],   # lift
    [-0.30, -0.650, -0.10, -2.200, -0.10, 1.500, -0.500],  # over the place pt
    [0.00, -0.785,  0.00, -2.356,  0.00, 1.571,  0.785],   # ready
]


class PandaScene:
    """Adapt a compiled Menagerie Panda model+data to the .step/.joint_positions/
    .site_pos surface the bridge speaks. site_pos(HAND) resolves the hand body,
    so the example code below is identical to the UR5e one."""
    def __init__(self, model, name="panda"):
        self.model, self.data, self.name, self.steps = model, mujoco.MjData(model), name, 0
        self._hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, HAND)
        mujoco.mj_forward(model, self.data)

    @property
    def nq(self): return int(self.model.nq)
    @property
    def nu(self): return int(self.model.nu)

    def step(self, action=None, n=1):
        if action is not None:
            self.data.ctrl[:] = action
        for _ in range(n):
            mujoco.mj_step(self.model, self.data); self.steps += 1

    def joint_positions(self): return self.data.qpos.copy()
    def joint_velocities(self): return self.data.qvel.copy()

    def site_pos(self, name):
        return self.data.xpos[self._hand].copy()          # name is ignored


def fk_body(model, d, q, bodyid):
    d.qpos[:ARM] = q; d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)
    return d.xpos[bodyid].copy()


def jacobian_body(model, d, q, bodyid):
    """Position Jacobian of the hand body for the first 7 (arm) DOF."""
    d.qpos[:ARM] = q; d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)
    J = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, d, J, None, bodyid)
    return J[:, :ARM], d.xpos[bodyid].copy()


def design():
    """FK the joint waypoints on the nominal Panda -> the Cartesian task."""
    nominal = mm.load(MODEL)
    scratch = mujoco.MjData(nominal)
    hid = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_BODY, HAND)
    cartesian = [fk_body(nominal, scratch, q, hid) for q in JOINT_WPTS]
    return nominal, np.array(JOINT_WPTS), np.array(cartesian)


class Controller:
    """Resolved-rate PD + clamped-integral control, identical law to the UR5e.
    Knows the nominal geometry only; reads encoders through the bridge. Returns
    the full nu-vector (7 arm + gripper) so it lands straight on ctrl."""
    def __init__(self, nominal, targets, cartesian, closed,
                 gain=6.0, lam=0.1, limit=0.6, ki=10.0, iwind=0.05, integ_gate=0.05,
                 kd=0.2):
        self.nominal, self.targets, self.cartesian = nominal, targets, cartesian
        self.closed = closed
        self.gain, self.lam, self.limit = gain, lam, limit
        self.ki, self.iwind = ki, iwind
        self.integ_gate = integ_gate
        self.kd = kd
        self.scratch = mujoco.MjData(nominal)
        self._hid = mujoco.mj_name2id(nominal, mujoco.mjtObj.mjOBJ_BODY, HAND)
        self._integ = np.zeros(3)
        self._dt = 1e-3

    def reset(self, dt):
        self._integ[:] = 0.0
        self._dt = float(dt)

    def command(self, i, q, v=None):
        arm_cmd = self.targets[i] if not self.closed else self._arm(i, q, v)
        return np.concatenate([arm_cmd, [GRIPPER]])

    def _arm(self, i, q, v):
        J, pos = jacobian_body(self.nominal, self.scratch, q[:ARM], self._hid)
        err = self.cartesian[i] - pos
        damp = self.kd * (v[:ARM] if v is not None else 0.0)
        if np.linalg.norm(err) < self.integ_gate:
            self._integ = np.clip(self._integ + err * self._dt, -self.iwind, self.iwind)
        corr = err + self.ki * self._integ
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(3), corr)
        offset = self.gain * dq - damp
        return self.targets[i] + np.clip(offset, -self.limit, self.limit)


def measure(bridge, ctrl):
    dt = float(bridge.scene.model.opt.timestep)
    settle = int(SETTLE_SECONDS / dt)
    errs = np.empty(len(ctrl.targets))
    for i in range(len(ctrl.targets)):
        ctrl.reset(dt)
        for _ in range(settle):
            q, v = bridge.read_state()
            bridge.send_command(ctrl.command(i, q, v))
            bridge.step()
        errs[i] = float(np.linalg.norm(bridge.scene.site_pos(HAND) - ctrl.cartesian[i]))
    return errs


def run_world(closed, nominal, targets, cartesian, seed, rand=None):
    scene = PandaScene(mm.load(MODEL), f"w{seed}")
    eff = None
    if rand is not None:
        rng = np.random.default_rng(seed)
        rand.sample(scene.model, rng)
        eff = rand.sample_effects(rng)
    with LoopbackBridge(scene, eff or RealWorldEffects()) as br:
        return measure(br, Controller(nominal, targets, cartesian, closed))


def main() -> int:
    ap = argparse.ArgumentParser(description="Franka Panda (Menagerie) pick-place sim-to-real")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    nominal, targets, cartesian = design()
    print("=" * 72)
    print(f"LitSim sim-to-real on the real Franka Panda (Menagerie, {MODEL})")
    print("=" * 72)
    print(f"nq={nominal.nq} nu={nominal.nu}  hand body='{HAND}' (no site)  "
          f"actuators: 7 position servos + gripper")
    print("\nCartesian task (FK of the joint waypoints on the nominal model), metres:")
    for q, p in zip(JOINT_WPTS, cartesian):
        print(f"  hand -> ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  ||r||={np.linalg.norm(p):.3f}")

    t0 = time.perf_counter()
    nom_o = run_world(False, nominal, targets, cartesian, -1)
    nom_c = run_world(True,  nominal, targets, cartesian, -1)
    print(f"\nNominal Panda hardware, max hand landing error:")
    print(f"  open-loop   {nom_o.max()*1000:5.1f} mm   (finite-gain servo: gravity droop)")
    print(f"  closed-loop {nom_c.max()*1000:5.1f} mm   (encoder feedback removes it)")

    rand = Randomizer(mass=(0.7, 1.3), damping=(0.4, 2.5),
                      gain=(0.7, 1.3), timestep=(0.8, 1.2), frictionloss=0.4)
    print(f"\nRandomised hardware worlds (mass +-30%, damping 0.4-2.5x, gain "
          f"+-30%, +latency/lag/noise/bias/friction), tolerance {REACH_TOL*1000:.0f} mm:")
    ow = [run_world(False, nominal, targets, cartesian, args.seed + k, rand)
          for k in range(args.worlds)]
    cw = [run_world(True,  nominal, targets, cartesian, args.seed + k, rand)
          for k in range(args.worlds)]
    owins = sum(1 for e in ow if (e <= REACH_TOL).all())
    cwins = sum(1 for e in cw if (e <= REACH_TOL).all())
    for tag, res, wins in (("open-loop", ow, owins), ("closed-loop", cw, cwins)):
        worst = max(e.max() for e in res) * 1000
        med = float(np.median([e.max() for e in res])) * 1000
        print(f"  {tag:11} reached {wins}/{args.worlds} ({100*wins/args.worlds:.0f}%) | "
              f"worst {worst:6.1f} mm | median {med:5.1f} mm")

    rate, orate = cwins / args.worlds, owins / args.worlds
    ok = rate >= 0.95 and cwins >= owins
    print(f"\n{'PASS' if ok else 'CHECK'}: shipped to {args.worlds} unseen randomised "
          f"Panda hardware worlds — closed-loop completed the pick-place "
          f"{100*rate:.0f}% of the time vs {100*orate:.0f}% open-loop, in "
          f"{time.perf_counter()-t0:.1f}s.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
