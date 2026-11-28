"""LitSim demo driver — Unitree G1 humanoid. Holds a static stance, reusing the
real controllers from examples/g1_stand_s2r.py: the naive fixed-base joint servo
on the left (which topples) vs gravity feedforward on the legs on the right.
Only the camera, the base-drop metric and the HUD copy live here."""
from __future__ import annotations

import videokit # noqa: F401  sets MUJOCO_GL + sys.path
import numpy as np
import mujoco_menagerie as mm

from litsim.domain import Randomizer
from litsim.hardware import LoopbackBridge
from scenelab import fit_cam, Side

import g1_stand_s2r as g1ex


def make_g1():
    nominal = mm.load(g1ex.MODEL)
    cam = fit_cam(nominal, elev=-8.0, azim=20.0)
    base_z0 = float(nominal.key_qpos[0][2])
    T = g1ex.T

    def side(mode):
        model = mm.load(g1ex.MODEL)
        Randomizer(mass=(0.8, 1.2), damping=(0.5, 2.0), gain=(0.8, 1.2),
                   timestep=(0.8, 1.2)).sample(model, np.random.default_rng(0))
        qa, va = g1ex.actuator_joint_addrs(model)
        qref = model.key_qpos[0][qa].copy()
        ff = model.key_ctrl[0].copy()
        scene = g1ex.HumanoidScene(model, f"{mode}video")
        s = Side(scene, cam)
        br = LoopbackBridge(scene, g1ex.effects_for(0))
        br.__enter__()
        dt = float(model.opt.timestep)

        def tick():
            if mode == "ff":
                br.send_command(ff)
            else:
                q, qv = br.read_state()
                u = np.clip(ff + g1ex.PD_KP * (qref - q[qa])
 - g1ex.PD_KD * qv[va], -300.0, 300.0)
                br.send_command(u)
            br.step()

        def err():
            return abs(float(scene.data.qpos[2]) - base_z0) * 1000.0
        s.tick, s.err, s.close = tick, err, (lambda: br.__exit__(None, None, None))
        return s

    meta = dict(steps=int(T / float(nominal.opt.timestep)),
                title="LitSim sim-to-real — Unitree G1 humanoid, two stance controllers",
                sub="heavier real limbs, motor lag, noisy encoders  ·  green = base holds within 20 mm",
                metric="base drop", fmt=lambda e: f"{e:5.1f} mm",
                lL="NAIVE  ·  copy a fixed-base arm's joint servo",
                lR="LITSIM  ·  gravity feedforward on the legs",
                foot="Same robot: the arm recipe topples it ({0}), LitSim's leg feedforward stands ({1}).",
                tolL=20.0, tolR=20.0)
    return meta, (lambda: side("pd")), (lambda: side("ff")), 1
