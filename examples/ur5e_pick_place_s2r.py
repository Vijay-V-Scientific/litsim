"""Sim-to-real on a FAITHFUL, REAL, popular robot: the Universal Robots UR5e.

LitSim's other examples use its own small hand-written arms so the physics is
tiny enough to read. This one drops in a real industrial manipulator — the
UR5e model from Google DeepMind's MuJoCo Menagerie (BSD-3-Clause) — to show
the same sim-to-real argument holds on a robot people actually buy.

You design a small pick-and-place on the nominal UR5e, then ship it to a real
arm whose link masses are not what you designed with and whose comms lag,
motors lag and sensors are noisy:

  open-loop   burn the joint-angle setpoints into the servos and hope. The UR5e
              joint servos are finite-gain, so when the real links are heavier
              than the model gravity pulls the arm into a small but real droop,
              and the end-effector misses the mark.
  closed-loop read the joint encoders through the bridge (noisy, delayed, as a
              real UR is), forward-kinematic the ACTUAL end-effector position on
              the known nominal geometry, and bias the setpoint by the joint
              step that closes the Cartesian gap. Feedback cancels the gravity
              droop open-loop cannot.

The controller never cheats: it sees only encoder joint angles (what a real
UR gives) plus the nominal link geometry. It never sees the true masses, the
end-effector site of the RANDOMISED arm, or the applied torques.

Run:
    cd litsim && MUJOCO_GL=egl PYTHONPATH=. python -u examples/ur5e_pick_place_s2r.py
    ... ur5e_pick_place_s2r.py --worlds 24 --seed 7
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

MODEL = "universal_robots_ur5e"
EE = "attachment_site"          # the UR5e tool flange (its only named site)
SETTLE_SECONDS = 1.5
REACH_TOL = 0.02               # 2 cm: a UR-class arm is expected to be accurate

# Joint configurations to visit (radians), well inside the joint limits — a
# small pick-and-place cycle. Their end-effector positions are found by FK on
# the nominal model and become the Cartesian task.
JOINT_WPTS = [
    [0.00, -1.40,  1.30, -1.30, -1.57,  0.00],   # ready
    [0.35, -1.10,  1.20, -1.50, -1.57,  0.00],   # out to the pick
    [0.00, -0.90,  1.40, -1.60, -1.57,  0.00],   # lift
    [-0.40, -1.10, 1.20, -1.50, -1.57,  0.00],   # over the place point
    [0.00, -1.40,  1.30, -1.30, -1.57,  0.00],   # ready
]


class UR5eScene:
    """Adapt a compiled Menagerie model+data to the small .step/.joint_positions
    / .site_pos surface the bridge and examples already speak. Touches no
    library file, so LitSim's own Scene/robot modules are untouched."""
    def __init__(self, model, name="ur5e"):
        self.model, self.data, self.name, self.steps = model, mujoco.MjData(model), name, 0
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
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return self.data.site_xpos[sid].copy() if sid >= 0 else None


def fk_site(model, d, q, name):
    """Where the named site is when the arm is at joint configuration q.
    `d` is a scratch MjData for `model` (MjModel is a C struct and cannot hold
    its own scratch, so the caller owns one)."""
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    return d.site_xpos[sid].copy()


def jacobian_site(model, d, q, name):
    d.qpos[:] = q; d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    J = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, d, J, None, sid)
    return J, d.site_xpos[sid].copy()


def design():
    """FK the joint waypoints on the nominal model -> the Cartesian task.
    Also returns the nominal geometry the controller will believe in."""
    nominal = mm.load(MODEL)
    scratch = mujoco.MjData(nominal)
    cartesian = [fk_site(nominal, scratch, q, EE) for q in JOINT_WPTS]
    return nominal, np.array(JOINT_WPTS), np.array(cartesian)


class Controller:
    """Host-side. Knows the nominal geometry only; reads encoders through the
    bridge. Proportional resolved-rate control (same law as the arm example):
    from the encoder reading, compute where the EE is, then bias the setpoint
    by the damped-least-squares joint step that closes the Cartesian gap."""
    def __init__(self, nominal, targets, cartesian, closed,
                 gain=6.0, lam=0.1, limit=0.6, ki=10.0, iwind=0.05, integ_gate=0.05,
                 kd=0.2):
        self.nominal, self.targets, self.cartesian = nominal, targets, cartesian
        self.closed = closed
        self.gain, self.lam, self.limit = gain, lam, limit
        self.ki, self.iwind = ki, iwind
        self.integ_gate = integ_gate          # only integrate within this of target
        self.kd = kd                          # velocity-damping gain (PD term)
        self.scratch = mujoco.MjData(nominal)   # the controller's beliefs live here
        self._integ = np.zeros(3)               # time-integrated position error (m.s)
        self._dt = 1e-3

    def reset(self, dt: float):
        """New waypoint: clear the integral so it cannot wind up during transit."""
        self._integ[:] = 0.0
        self._dt = float(dt)

    def command(self, i, q, v=None):
        if not self.closed:
            return self.targets[i]
        J, pos = jacobian_site(self.nominal, self.scratch, q, EE)
        err = self.cartesian[i] - pos
        # PD damping: subtract measured joint velocity from the commanded correction.
        # The stiff position servo actively brakes against v, which is exactly the
        # momentum that carried the pure-P arm past the target. v is the (noisy)
        # encoder velocity in rad/s; kd is the damping weight in seconds. With
        # kd=0 this is the original proportional-only law (unchanged); kd>0 turns
        # it into a PD controller whose damping ratio we tune in diagnose_overshoot.
        damp = self.kd * (v if v is not None else 0.0)
        # Integral term kills the constant gravity droop that open-loop and
        # pure-proportional both leave behind. It integrates real time (the
        # bridge runs at 1 kHz), and the anti-windup clamp bounds it so a long
        # transit toward a far waypoint cannot saturate it. ki*iwind is the most
        # correction the integrator can supply (here 20*0.04 = 0.8 -> plenty for
        # a 1-2 cm droop); the integral reaches the droop in ~1 s of settling.
        # Anti-windup: only integrate once we are already close to the waypoint
        # (the droop regime). During the transit of a far waypoint the error is
        # huge and integrating it saturates the term, which then overshoots the
        # target harder than open-loop would — worse than no integral at all.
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
        ctrl.reset(dt)                 # fresh integral for each waypoint
        for _ in range(settle):
            q, v = bridge.read_state()
            bridge.send_command(ctrl.command(i, q, v))
            bridge.step()
        errs[i] = float(np.linalg.norm(bridge.scene.site_pos(EE) - ctrl.cartesian[i]))
    return errs


def run_world(closed, nominal, targets, cartesian, seed, rand=None):
    scene = UR5eScene(mm.load(MODEL), f"w{seed}")
    eff = None
    if rand is not None:
        rng = np.random.default_rng(seed)
        rand.sample(scene.model, rng)
        eff = rand.sample_effects(rng)
    with LoopbackBridge(scene, eff or RealWorldEffects()) as br:
        return measure(br, Controller(nominal, targets, cartesian, closed))


def main() -> int:
    ap = argparse.ArgumentParser(description="UR5e (Menagerie) pick-place sim-to-real")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    nominal, targets, cartesian = design()
    print("=" * 72)
    print(f"LitSim sim-to-real on the real UR5e (MuJoCo Menagerie, {MODEL})")
    print("=" * 72)
    print(f"nq={nominal.nq} nu={nominal.nu}  EE site='{EE}'  "
          f"actuators: position servos (ctrl = joint angle, rad)")
    print("\nCartesian task (FK of the joint waypoints on the nominal model), metres:")
    for q, p in zip(JOINT_WPTS, cartesian):
        print(f"  EE -> ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  "
              f"||r||={np.linalg.norm(p):.3f}")

    t0 = time.perf_counter()
    nom_o = run_world(False, nominal, targets, cartesian, -1)
    nom_c = run_world(True,  nominal, targets, cartesian, -1)
    print(f"\nNominal UR5e hardware, max end-effector landing error:")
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
          f"UR5e hardware worlds — closed-loop completed the pick-place "
          f"{100*rate:.0f}% of the time vs {100*orate:.0f}% open-loop, in "
          f"{time.perf_counter()-t0:.1f}s.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
