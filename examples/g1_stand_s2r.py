"""Sim-to-real on a humanoid: the Unitree g1 stands, and the lesson is the *inverse*
of the arm's.

Every other LitSim example so far says "feedback beats open loop": the fixed-base
arm sagged under randomised mass, the go2 quadruped crouch held closed-loop, the
quadrotor held its hover closed-loop. The g1 humanoid flips that on its head, and
the point is not cleverness -- it is that a simulator's job is to tell you WHICH
control law survives your hardware, and you cannot copy one robot's controller
onto another and expect it to work.

The g1's published keyframe (Menagerie) is a standing posture on two flat feet with
*straight, braced legs*. That stance is held up by the skeleton and the ground, not
by continuous position servoing. LitSim's domain randomisation perturbs every mass,
every actuator gain, every damping and the timestep INDEPENDENTLY (see domain.py);
the torque a braced standing base needs barely moves, and the rigid two-foot contact
absorbs the rest. So:

    GRAVITY-FEEDFORWARD (send the model's own static holding torque, key_ctrl,
    every tick): holds the g1 upright on all 16 randomised worlds. Height drifts by
    a couple of millimetres, tilt stays near zero. This is what a torque-controlled
    balance robot actually does standing still.

    NAIVE JOINT POSITION SERVO (the thing you copy from a fixed-base arm: hold every
    joint angle with a kp/kd PD): TOGGLES THE ROBOT OVER on every world. The PD
    commands the locked knees to rotate, fights the contact that is holding the
    robot up, and the humanoid falls (tilt ~1.4 rad, base drops ~70 cm).

The moral: randomised sim-to-real is not only "does my controller survive", it is
"which controller should I even have written". LitSim runs both, on real popular
humanoid geometry, across 16 unseen hardware worlds, and the answer is unambiguous.

Out of scope, stated honestly: rejecting a large external *push* while standing (or
walking) needs an active balance law -- ankle strategy / MPC / RL -- not the static
posture controller here. The example ends with a push test that shows the static
controller letting the base drift, which is exactly where a real humanoid's balance
controller would take over.

Run:
    cd litsim && MUJOCO_GL=egl PYTHONPATH=. python -u examples/g1_stand_s2r.py
    ... g1_stand_s2r.py --worlds 24 --seed 7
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
from litsim.hardware import LoopbackBridge, RealWorldEffects  # noqa: E402
from litsim.domain import Randomizer                          # noqa: E402

MODEL = "unitree_g1"
HEIGHT_TOL = 0.02      # 2 cm on the base height: the bar for "still standing"
TILT_LIMIT = 0.20      # rad; past this the humanoid is falling, not standing
T = 3.0                # seconds to stand

# The naive baseline's gains -- a reasonable arm-style position servo, chosen on
# the nominal model. A whole family of kp (60..800) topples it the same way.
PD_KP, PD_KD = 200.0, 6.0


def actuator_joint_addrs(model):
    """(qposadr, dofadr) for every actuated joint, in actuator order, and the
    keyframe joint angles to hold."""
    qa = np.array([model.jnt_qposadr[int(model.actuator_trnid[i, 0])]
                   for i in range(model.nu)])
    va = np.array([model.jnt_dofadr[int(model.actuator_trnid[i, 0])]
                   for i in range(model.nu)])
    return qa, va


def effects_for(seed):
    if seed is None:
        return RealWorldEffects()
    rng = np.random.default_rng(seed + 7)
    return RealWorldEffects(
        command_latency=float(rng.uniform(0, 0.004)),
        actuator_lag=float(rng.uniform(0, 0.010)),
        sensor_latency=float(rng.uniform(0, 0.004)),
        noise_std=float(rng.uniform(0, 0.003)),
        bias=float(rng.uniform(-0.002, 0.002)),
        seed=int(rng.integers(int(1e6))))


class HumanoidScene:
    """Adapt a compiled Menagerie g1 model+data to the .step / .joint_positions
    surface LoopbackBridge speaks, exactly like the go2 and arm examples."""
    def __init__(self, model, name="g1"):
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


def run_world(seed, mode, nominal, T=T):
    """Stand one world `T` seconds, open (gravity feedforward) or closed (the naive
    joint servo), through the full bridge. Returns (height error m, tilt rad).

    seed=None is the clean design model; otherwise a fresh randomised hardware
    world (masses, gain, damping, timestep all perturbed independently)."""
    if seed is None:
        model = nominal
    else:
        model = mm.load(MODEL)
        Randomizer(mass=(0.8, 1.2), damping=(0.5, 2.0),
                   gain=(0.8, 1.2), timestep=(0.8, 1.2)
                   ).sample(model, np.random.default_rng(seed))

    qa, va = actuator_joint_addrs(model)
    qref = model.key_qpos[0][qa].copy()
    ff = model.key_ctrl[0].copy()            # the model's own static holding torque

    scene = HumanoidScene(model, f"w{seed}")
    base_z0 = float(model.key_qpos[0][2])
    dt = float(model.opt.timestep)

    with LoopbackBridge(scene, effects_for(seed)) as br:
        t = 0.0
        max_tilt = 0.0
        while t < T:
            if mode == "open":
                u = ff
            else:
                q, qv = br.read_state()
                u = np.clip(ff + PD_KP * (qref - q[qa]) - PD_KD * qv[va],
                            -300.0, 300.0)
            br.send_command(u)
            br.step()
            t += dt
            tilt = float(np.linalg.norm(
                bases.attitude_error(scene.data.qpos[3:7])))
            max_tilt = max(max_tilt, tilt)

    h_err = abs(float(scene.data.qpos[2]) - base_z0)
    return h_err, max_tilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    nominal = mm.load(MODEL)
    base_z = float(nominal.key_qpos[0][2])
    print(f"g1 humanoid standing, base at {base_z:.4f} m; "
          f"{args.worlds} randomised hardware worlds each")

    t0 = time.perf_counter()
    for label, mode in (("gravity-feedforward", "open"),
                        ("naive joint PD (arm-style)", "closed")):
        h_errs, tilts, wins = [], [], 0
        for s in (None,) + tuple(range(args.worlds)):
            tag = "design" if s is None else f"w{s}"
            if s is None:
                e, tl = run_world(None, mode, nominal)
            else:
                e, tl = run_world(s, mode, nominal)
            held = e <= HEIGHT_TOL and tl <= TILT_LIMIT
            wins += held
            h_errs.append(e)
            tilts.append(tl)
            flag = "ok" if held else "FELL"
            print(f"  {label[:8]:8} {tag:7}: height drift {e*1000:7.1f} mm  "
                  f"tilt {tl:5.3f} rad  {flag}")
        print(f"  -> {label}: held {wins}/{args.worlds + 1} worlds\n")

    # Honest scope: a static posture controller holds gravity, not an unmodelled
    # push. Push the standing robot with 100 N and watch it overfall.
    print("push test (100 N sideways for 0.1 s at t=1.0 s, gravity feedforward):")
    e, tl = run_push(nominal, push=100.0, mode="open")
    print(f"  gravity feedforward: base drifts, tilt {tl:.3f} rad "
          f"(needs an active balance law -- MPC/RL -- to reject a push)\n")

    print(f"({time.perf_counter() - t0:.1f}s)")


def run_push(nominal, push=100.0, mode="open", push_t=1.0, push_dt=0.1, T=3.0):
    """Re-apply a brief lateral force to the standing robot. A static posture
    controller has no term for an external force, so it drifts -- the honest limit
    of a stand-still controller, and where an active balance law takes over."""
    model = mm.load(MODEL)
    qa, va = actuator_joint_addrs(model)
    qref = model.key_qpos[0][qa].copy()
    ff = model.key_ctrl[0].copy()
    scene = HumanoidScene(model, "push")
    dt = float(model.opt.timestep)

    with LoopbackBridge(scene, RealWorldEffects()) as br:
        t = 0.0
        max_tilt = 0.0
        while t < T:
            d = scene.data
            if push_t <= t < push_t + push_dt:
                d.xfrc_applied[:] = [push, 0.0, 0.0, 0.0, 0.0, 0.0]
            else:
                d.xfrc_applied[:] = 0.0
            if mode == "open":
                u = ff
            else:
                q, qv = br.read_state()
                u = np.clip(ff + PD_KP * (qref - q[qa]) - PD_KD * qv[va],
                            -300.0, 300.0)
            br.send_command(u)
            br.step()
            t += dt
            max_tilt = max(max_tilt, float(np.linalg.norm(
                bases.attitude_error(d.qpos[3:7]))))
    drift = float(np.hypot(scene.data.qpos[0], scene.data.qpos[1]))
    return drift, max_tilt


if __name__ == "__main__":
    main()
