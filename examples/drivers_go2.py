"""LitSim demo driver — Unitree Go2 quadruped. Holds a crouch through the full
hardware bridge, reusing the real controller from examples/go2_balance_s2r.py:
a joint PD on the left (the naive approach) vs the BalanceController on the
right. Only the camera, the height metric and the HUD copy live here; the
physics, the randomised world and both controllers are the example's."""
from __future__ import annotations

import videokit # noqa: F401  sets MUJOCO_GL + sys.path
import numpy as np
import mujoco_menagerie as mm

from litsim import bases
from litsim.domain import Randomizer
from litsim.hardware import LoopbackBridge
from scenelab import fit_cam, Side

import go2_balance_s2r as go2ex


def make_go2():
    nominal = mm.load(go2ex.MODEL)
    leg_ci = bases.leg_ctrl_indices(nominal, 6, 12)
    qhome = go2ex.home_leg_posture(nominal)
    T = 4.0
    ZC = 0.245          # deeper demo crouch: tracked to ~4 mm, open-loop sags ~18 mm
    cam = fit_cam(nominal, margin=1.5, elev=-22.0, track="base")

    def side(mode):
        model = mm.load(go2ex.MODEL)
        Randomizer(mass=(0.8, 1.2), damping=(0.5, 2.0), gain=(0.8, 1.2),
                   timestep=(0.8, 1.2)).sample(model, np.random.default_rng(0))
        scene = go2ex.Go2Scene(model, f"{mode}video")
        qa, va = go2ex.leg_joint_addrs(model, leg_ci)
        if mode == "open":
            def command(q, v):
                u = np.zeros(model.nu)
                u[leg_ci] = np.clip(120.0 * (qhome - q[qa]) - 2.0 * v[va], -45, 45)
                return u
        else:
            bc = bases.BalanceController(model, leg_ci, q_stance_leg=qhome,
 z_des=ZC, settle_steps=200,
 eps=0.02, **go2ex.GAINS)
            def command(q, v, _t=[0.0]):
                _t[0] += float(model.opt.timestep)
                bc.z_des = go2ex.Z_EQ + (ZC - go2ex.Z_EQ) \
                    * min(_t[0] / 1.5, 1.0)
                return bc.command(q, v, dt=float(model.opt.timestep),
 use_integral=(_t[0] > 1.8))
        s = Side(scene, cam)
        br = LoopbackBridge(scene, go2ex.effects_for(0))
        br.__enter__()

        def tick():
            q, v = br.read_state()
            br.send_command(command(q, v))
            br.step()

        def err():
            return abs(float(scene.data.qpos[2]) - ZC) * 1000.0
        s.tick, s.err, s.close = tick, err, (lambda: br.__exit__(None, None, None))
        return s

    meta = dict(steps=int(T / float(nominal.opt.timestep)),
                title="LitSim sim-to-real — Unitree Go2 quadruped, two controllers",
                sub="heavier real body, motor lag, noisy encoders  ·  green = crouch within 10 mm",
                metric="crouch height error", fmt=lambda e: f"{e:5.1f} mm",
                lL="OPEN-LOOP  ·  hold posture with a joint PD",
                lR="LITSIM CLOSED-LOOP  ·  balance feedback",
                foot="Same unseen body: open-loop holds {0}, LitSim closed-loop holds the crouch to {1}.",
                tolL=10.0, tolR=10.0)
    return meta, (lambda: side("open")), (lambda: side("closed")), 6
