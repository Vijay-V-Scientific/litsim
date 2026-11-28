"""LitSim demo driver — Skydio X2 quadrotor. Holds a hover, then takes a
lateral gust, reusing the real pilot from examples/skydio_hover_s2r.py: a burnt
open-loop rotor command on the left vs the position-feedback Pilot on the
right. Only the camera, the hover-point metric and the HUD copy live here."""
from __future__ import annotations

import videokit # noqa: F401  sets MUJOCO_GL + sys.path
import numpy as np
import mujoco_menagerie as mm

from litsim.domain import Randomizer
from litsim.hardware import LoopbackBridge
from scenelab import sky_cam, Side

import skydio_hover_s2r as skyex


def make_skydio():
    cam = sky_cam()

    def side(mode):
        model = mm.load(skyex.MODEL)
        Randomizer(mass=(0.8, 1.2), gain=(0.8, 1.2), damping=(0.5, 2.0),
                   timestep=(0.8, 1.2)).sample(model, np.random.default_rng(0))
        scene = skyex.SkydioScene(model)
        nominal_ctrl = model.key_ctrl[0].copy()
        pilot = skyex.Pilot(skyex.GAINS, model) if mode != "open" else None
        s = Side(scene, cam)
        br = LoopbackBridge(scene, skyex._effects_for_seed(0))
        br.__enter__()
        _t = [0.0]
        dt = float(model.opt.timestep)

        def tick():
            q, v = br.read_state()
            if pilot is None:
                br.send_command(nominal_ctrl)
            else:
                br.send_command(pilot.command(q, v, _t[0], dt))
            if skyex.GUST[0] <= _t[0] < skyex.GUST[1]:
                scene.data.xfrc_applied[:] = [skyex.GUST[2], 0, 0, 0, 0, 0]
            else:
                scene.data.xfrc_applied[:] = 0
            br.step()
            _t[0] += dt

        def err():
            q = scene.data.qpos
            return float(np.linalg.norm(q[:3] - np.array([0.0, 0.0, skyex.Z_HOVER]))) * 100.0
        s.tick, s.err, s.close = tick, err, (lambda: br.__exit__(None, None, None))
        return s

    meta = dict(steps=int(skyex.T / 0.01),
                title="LitSim sim-to-real — Skydio X2 quadrotor, two controllers",
                sub="a 1.2 N gust hits at t = 2.5 s  ·  green = hold within 15 cm",
                metric="hover-point error", fmt=lambda e: f"{e:5.1f} cm",
                lL="OPEN-LOOP  ·  burn the nominal rotor command",
                lR="LITSIM CLOSED-LOOP  ·  position feedback",
                foot="Same gust: open-loop drifts {0} off station, LitSim closed-loop holds {1}.",
                tolL=15.0, tolR=15.0)
    return meta, (lambda: side("open")), (lambda: side("closed")), 2
