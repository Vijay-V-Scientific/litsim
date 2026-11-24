"""Tests for the sim-to-real layer: the wire protocol, a SerialBridge running
over a real pty pair, closed-loop balance through the loopback robot, and the
domain randomiser. Everything here runs headless with no board attached."""
import math
import os
import pty
import threading
import tty

import numpy as np
import pytest

import litsim
from litsim.core import Scene, CARTPOLE
from litsim.hardware import (encode_command, encode_state, decode,
                             RealWorldEffects, LoopbackBridge)
from litsim.domain import Randomizer
from litsim.sim2real import design_balance_gain, balance_episode, UP, HOLD_TOL


def test_protocol_command_round_trip():
    u = np.array([0.5, -1.25])
    assert decode(encode_command(u))[0] == "C"
    assert decode(encode_command(u))[1].tolist() == pytest.approx(u, abs=1e-6)


def test_protocol_state_round_trip():
    q, v = np.array([0.0, UP]), np.array([0.1, -0.2])
    kind, arr = decode(encode_state(q, v))
    assert kind == "S"
    assert len(arr) == 4
    assert arr[:2] == pytest.approx(q, abs=1e-6)
    assert arr[2:] == pytest.approx(v, abs=1e-6)


def test_serialbridge_over_real_pty():
    """A fake robot (our thread) writes state bytes into a pty; SerialBridge
    reads them on the other end with real file I/O through pyserial. This is
    the same code path a /dev/ttyACM0 board takes."""
    # A real pseudo-terminal pair. SerialBridge opens the slave by its device
    # path (like /dev/ttyACM0) and does genuine termios I/O; our fake robot
    # lives on the master end, reading commands and replying with state.
    from litsim.hardware import SerialBridge
    master, slave = pty.openpty()
    tty.setraw(master)
    slave_path = os.ttyname(slave)

    def fake_robot():
        buf = b""
        while True:
            try:
                chunk = os.read(master, 256)
            except OSError:
                return                       # slave closed
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                kind, arr = decode(line)
                if kind == "C":
                    os.write(master, encode_state(np.zeros(2), np.zeros(2)))

    t = threading.Thread(target=fake_robot, daemon=True); t.start()
    br = SerialBridge(slave_path, 115200)
    try:
        br.send_command(np.array([0.7]))
        q, v = br.read_state()
        assert len(q) == 2 and len(v) == 2 and abs(max(q.max(), v.max())) < 1e-9
    finally:
        br.close(); os.close(master); os.close(slave)


def test_bridge_is_perfect_when_effects_are_zero():
    sc = Scene(CARTPOLE, "s")
    br = LoopbackBridge(sc, RealWorldEffects())
    assert br.e.is_perfect


def test_balances_through_loopback_perfect():
    sc = Scene(CARTPOLE, "s")
    r = balance_episode(sc, RealWorldEffects(), K=design_balance_gain()["K"])
    assert r["holds"] and r["end_deg"] < 1.0


def test_balances_through_loopback_under_effects():
    eff = RealWorldEffects(command_latency=0.004, actuator_lag=0.008,
                           noise_std=0.003, deadzone=0.015, seed=3)
    r = balance_episode(Scene(CARTPOLE, "s"), eff, K=design_balance_gain()["K"])
    assert r["holds"], r


def test_domain_randomiser_reproducible_and_perturbs():
    a, b = Scene(CARTPOLE, "m1"), Scene(CARTPOLE, "m2")
    f1 = Randomizer(seed=5).sample(a.model, np.random.default_rng(1))
    f2 = Randomizer(seed=5).sample(b.model, np.random.default_rng(1))
    assert f1 == f2 # reproducible
    assert f1["mass"] != 1.0                                 # actually perturbs
    assert not np.allclose(a.model.body_mass,
                           Scene(CARTPOLE, "m3").model.body_mass)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_controller_survives_randomised_worlds(seed):
    """The claim under test: one gain designed on the nominal model holds on a
    randomised world through the bridge."""
    rng = np.random.default_rng(seed)
    r = Randomizer(seed=seed)
    for _ in range(3):
        sc = Scene(CARTPOLE, "w")
        r.sample(sc.model, rng)
        res = balance_episode(sc, r.sample_effects(rng),
                              K=design_balance_gain()["K"], seconds=3.0)
        assert res["holds"], res
