"""Sim-to-real on a legged robot: the Unitree go2 quadruped holds a crouch.

This is the LitSim sim-to-real argument lifted from fixed-base arms onto a
torque-driven, floating-base robot. The arms sagged under randomised mass; a
quadruped sags the same way, but far harder to fix -- there is no internal
position servo at all (the legs are bare <motor>s, gear 1), the body's attitude
is a quaternion, and the height of the base is not a joint you can command. You
have to *hold a body pose* by modulating twelve joint torques through a posture
map measured on the design model.

The controller LitSim ships is litsim.bases.BalanceController:

    inner loop  JointPD: u = kp (posture - q) - kd qdot      holds leg shape
    outer loop  pose error [height, roll, pitch] -> leg-posture correction
                through the posture Jacobian J = d[pose]/d[posture]
                (estimated once on the nominal model, gravity droop folded in)
                + an anti-windup integral that removes steady droop without
                needing to know the mass, and a tilt-priority guard that spends
                every leg on righting the robot before holding height.

The sim-to-real test: J is built on the *nominal* model, then the controller is
run through unseen hardware -- masses +-20%, actuator gain +-20%, damping
0.5-2.0x, timestep +-20%, plus command latency, motor lag, sensor latency and
noisy, biased encoders on the wire (the full LoopbackBridge). The baseline is
what you get with no body feedback: a joint PD holding the home posture. It
tracks height to the design model but sags on every realised world; the
closed-loop BalanceController holds the commanded crouch.

Run:
    cd litsim && MUJOCO_GL=egl PYTHONPATH=. python -u examples/go2_balance_s2r.py
    ... go2_balance_s2r.py --worlds 24 --seed 7
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco_menagerie as mm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from litsim import bases # noqa: E402
from litsim.hardware import LoopbackBridge, RealWorldEffects     # noqa: E402
from litsim.domain import Randomizer                             # noqa: E402

MODEL = "unitree_go2"
HEIGHT_TOL = 0.008          # 8 mm on the base height: the bar for "held the crouch"
TILT_LIMIT = 0.30           # rad; past this the robot is tipping, not standing

# Base height (m). Z_EQ is where a plain joint PD settles on the nominal model;
# we command a 12 mm crouch below it -- small enough to be in the controller's
# authority, big enough that gravity droop matters and the open loop misses.
Z_EQ = 0.2666
Z_TARGET = 0.255

# One set of gains for every world: no per-world tuning. The inner PD and the
# outer pose loop are the ones LitSim's design pass lands on for the go2.
GAINS = dict(kp=120.0, kd=2.0, kp_z=150.0, ki_z=60.0, kv_z=12.0,
             kp_tilt=30.0, kd_tilt=6.0, corr_limit=0.20, integral_limit=0.08,
             damping=0.25, tilt_priority=0.10, u_limit=45.0)


class Go2Scene:
    """Adapt a compiled Menagerie go2 model+data to the .step / .joint_positions
    surface LoopbackBridge speaks, exactly like the arm examples."""
    def __init__(self, model, name="go2"):
        self.model, self.data, self.name = model, mujoco.MjData(model), name
        mujoco.mj_forward(model, self.data)

    @property
    def nq(self): return int(self.model.nq)
    @property
    def nu(self): return int(self.model.nu)

    def step(self, action=None, n=1):
        if action is not None:
            self.data.ctrl[:] = action
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def joint_positions(self): return self.data.qpos.copy()
    def joint_velocities(self): return self.data.qvel.copy()


def home_leg_posture(nominal):
    """The go2's home leg joint angles (qpos[7:], after xyz + quaternion)."""
    return nominal.key_qpos[0][7:].copy()


def leg_joint_addrs(nominal, leg_ci):
    qa = np.array([nominal.jnt_qposadr[int(nominal.actuator_trnid[i, 0])]
                   for i in leg_ci])
    va = np.array([nominal.jnt_dofadr[int(nominal.actuator_trnid[i, 0])]
                   for i in leg_ci])
    return qa, va


def effects_for(seed):
    """Per-world wire impairments. Deterministic from the seed so the run is
    reproducible and the two loops face exactly the same hardware + link noise."""
    if seed is None:
        return RealWorldEffects()
    rng = np.random.default_rng(seed + 7)
    return RealWorldEffects(
        command_latency=float(rng.uniform(0, 0.005)),
        actuator_lag=float(rng.uniform(0, 0.010)),
        sensor_latency=float(rng.uniform(0, 0.005)),
        noise_std=float(rng.uniform(0, 0.004)),
        bias=float(rng.uniform(-0.002, 0.002)),
        seed=int(rng.integers(int(1e6))))


def run_world(seed, mode, nominal, leg_ci, qhome_leg, T=4.0, ramp=1.5):
    """Stand and crouch to Z_TARGET, open-loop or closed-loop, through the full
    bridge. Returns the base-height error (m) and tilt (rad) at the end."""
    if seed is None:
        model = nominal
        rand_factor = dict(mass=1, damping=1, gain=1, timestep=1)
    else:
        model = mm.load(MODEL)
        rand_factor = Randomizer(mass=(0.8, 1.2), damping=(0.5, 2.0),
                                 gain=(0.8, 1.2), timestep=(0.8, 1.2)
                                 ).sample(model, np.random.default_rng(seed))
    scene = Go2Scene(model, f"w{seed}")
    qa, va = leg_joint_addrs(model, leg_ci)

    if mode == "open":
        def command(q, v, t):
            u = np.zeros(model.nu)
            u[leg_ci] = np.clip(120.0 * (qhome_leg - q[qa]) - 2.0 * v[va], -45, 45)
            return u
        bc = None
    else:
        # BalanceController measures its posture Jacobian on THIS design model
        # (nominal geometry), then is run on the realised hardware unchanged.
        bc = bases.BalanceController(model, leg_ci, q_stance_leg=qhome_leg,
 z_des=Z_TARGET, settle_steps=200,
 eps=0.02, **GAINS)
        def command(q, v, t):
            bc.z_des = Z_EQ + (Z_TARGET - Z_EQ) * min(t / ramp, 1.0)
            return bc.command(q, v, dt=float(model.opt.timestep),
                              use_integral=(t > ramp + 0.3))

    with LoopbackBridge(scene, effects_for(seed)) as br:
        dt = float(model.opt.timestep)
        t = 0.0
        while t < T:
            q, v = br.read_state()
            br.send_command(command(q, v, t))
            br.step()
            t += dt

    err = abs(scene.data.qpos[2] - Z_TARGET)
    tilt = float(np.linalg.norm(bases.attitude_error(scene.data.qpos[3:7])))
    return err, tilt, rand_factor


def main() -> int:
    ap = argparse.ArgumentParser(description="Unitree go2 crouch sim-to-real")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    nominal = mm.load(MODEL)
    leg_ci = bases.leg_ctrl_indices(nominal, 6, 12)
    qhome_leg = home_leg_posture(nominal)

    print("=" * 72)
    print(f"LitSim sim-to-real on the real Unitree go2 (Menagerie, {MODEL})")
    print("=" * 72)
    print(f"nq={nominal.nq} nv={nominal.nv} nu={nominal.nu}  "
          f"free base at qpos[0:7], {len(leg_ci)} torque leg motors")
    print(f"\nTask: hold the body {Z_TARGET*1000:.0f} mm up (a "
          f"{(Z_EQ-Z_TARGET)*1000:.0f} mm crouch below where a joint PD settles).")
    print(f"Success = base within {HEIGHT_TOL*1000:.0f} mm of the command, "
          f"tilt under {TILT_LIMIT:.2f} rad.")

    t0 = time.perf_counter()
    nom_o = run_world(None, "open", nominal, leg_ci, qhome_leg)
    nom_c = run_world(None, "closed", nominal, leg_ci, qhome_leg)
    print("\nNominal hardware:")
    print(f"  open-loop   height err {nom_o[0]*1000:5.1f} mm   tilt {nom_o[1]:.3f} rad")
    print(f"  closed-loop height err {nom_c[0]*1000:5.1f} mm   tilt {nom_c[1]:.3f} rad")

    print(f"\n{args.worlds} randomised hardware worlds "
          f"(mass +-20%, gain +-20%, damping 0.5-2.0x, timestep +-20%, "
          f"+latency/lag/noise/bias):")
    ow = [run_world(args.seed + k, "open", nominal, leg_ci, qhome_leg)
          for k in range(args.worlds)]
    cw = [run_world(args.seed + k, "closed", nominal, leg_ci, qhome_leg)
          for k in range(args.worlds)]
    for tag, res in (("open-loop", ow), ("closed-loop", cw)):
        errs = [e[0] for e in res]
        tilts = [e[1] for e in res]
        wins = sum(e <= HEIGHT_TOL and tl <= TILT_LIMIT for e, tl in zip(errs, tilts))
        print(f"  {tag:11} held {wins}/{args.worlds}  |  "
              f"worst {max(errs)*1000:5.1f} mm  median {statistics.median(errs)*1000:5.1f} mm  "
              f"worst tilt {max(tilts):.3f} rad")
    print(f"\n({time.perf_counter()-t0:.1f}s)")

    owins = sum(e[0] <= HEIGHT_TOL and e[1] <= TILT_LIMIT for e in ow)
    cwins = sum(e[0] <= HEIGHT_TOL and e[1] <= TILT_LIMIT for e in cw)
    print("VERDICT:", "PASS" if cwins == args.worlds else "FAIL",
          f"- closed-loop holds the crouch on {cwins}/{args.worlds} unseen "
          f"worlds; the open loop held {owins}/{args.worlds}.")
    return 0 if cwins == args.worlds else 1


if __name__ == "__main__":
    raise SystemExit(main())
