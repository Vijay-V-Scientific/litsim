"""Sim-to-real bridge: one interface, swappable transports.

The controller you design in simulation and the controller you run on hardware
are the SAME code; only the thing it talks to changes. Every transport speaks
one tiny line protocol so an Arduino can be written in twenty lines:

    host -> robot   C <u0> <u1> ...        (command, one actuator per field)
    robot -> host   S <q0> ... <v0> ...     (state, positions then velocities)

Transports here:
  LoopbackBridge  - the "fake robot": runs MuJoCo but hides it behind real
                    hardware behaviour (command latency, actuator lag, sensor
                    noise/bias/deadzone, observation delay). This is how the
                    bridge is tested with no board attached.
  SerialBridge    - pyserial, the same protocol, for Arduino/ESP32/RP2040.
  (add your own by subclassing HardwareBridge: implement send_command/read_state)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .core import Scene
from .bases import find_free_joint, quat_normalize


# ---- the wire protocol (mirrored exactly by firmware/litsim_serial.ino) -----
def encode_command(u) -> bytes:
    return ("C " + " ".join(f"{float(x):.6f}" for x in np.atleast_1d(u))).encode() + b"\n"


def encode_state(q, v) -> bytes:
    return ("S " + " ".join(f"{float(x):.6f}" for x in
            np.concatenate([np.atleast_1d(q), np.atleast_1d(v)]))).encode() + b"\n"


def decode(line: bytes) -> tuple[str, np.ndarray]:
    parts = line.strip().split()
    if not parts:
        raise ValueError("empty line")
    return parts[0].decode(), np.array([float(p) for p in parts[1:]], float)


# ---- how the real world differs from the clean simulation -------------------
@dataclass
class RealWorldEffects:
    """What a real actuator and sensor add on top of the clean simulator.
    All zero => the loopback is a perfect replica (useful as a baseline).
    Times are in seconds; the bridge converts them to steps with the scene dt."""
    command_latency: float = 0.0     # host->robot delay (comms + driver)
    actuator_lag: float = 0.0        # 1st-order motor lag, time constant
    sensor_latency: float = 0.0      # robot->host delay (sampling + comms)
    noise_std: float = 0.0           # white noise added to each reading
    bias: float = 0.0                # constant sensor offset
    deadzone: float = 0.0            # commands smaller than this -> 0 (static friction)
    seed: int = 0

    @property
    def is_perfect(self) -> bool:
        return (self.command_latency == 0 and self.actuator_lag == 0
                and self.sensor_latency == 0 and self.noise_std == 0
                and self.bias == 0 and self.deadzone == 0)


# ---- the interface----------
class HardwareBridge:
    """Subclass and implement send_command/read_state for a new device."""
    def send_command(self, u) -> None:
        raise NotImplementedError
    def read_state(self):
        raise NotImplementedError
    def close(self) -> None:
        pass
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.close()


class LoopbackBridge(HardwareBridge):
    """A real robot made of simulation. Physics runs in MuJoCo but the control
    loop cannot see it directly: it sends a command that arrives late and is
    low-passed by the motor, and reads a state that arrives late, biased and
    noisy. A controller that balances the pole through this bridge has survived
    the parts of the real world the clean simulator leaves out."""
    def __init__(self, scene: Scene, effects: RealWorldEffects | None = None):
        self.scene = scene
        self.e = effects or RealWorldEffects()
        self.rng = np.random.default_rng(self.e.seed)
        dt = float(scene.model.opt.timestep)
        self._delay_cmd = int(round(self.e.command_latency / dt))
        self._delay_obs = int(round(self.e.sensor_latency / dt))
        self._alpha = 1.0 - float(np.exp(-dt / self.e.actuator_lag)) if self.e.actuator_lag else 1.0
        nu = int(scene.model.nu)
        self._cmd_buf = [np.zeros(nu) for _ in range(self._delay_cmd + 1)]
        self._applied = np.zeros(nu)            # what the motor last produced
        nq, nv = int(scene.model.nq), int(scene.model.nv)
        # A floating base stores its attitude as a unit quaternion (qpos
        # [qa+3:qa+7]). Sensor noise/bias must not be smeared straight across it,
        # or the reading stops being an orientation: the bridge finds that slice
        # and renormalises it after perturbing. Fixed-base models (nq == nv, the
        # arms and cartpole) have no free joint and keep the old behaviour.
        fq = find_free_joint(scene.model)
        self._quat = None if fq is None else slice(fq[0] + 3, fq[0] + 7)
        self._obs_buf = [(scene.joint_positions(), scene.joint_velocities())
                         for _ in range(self._delay_obs + 1)]

    def step(self):
        """One control period: apply the command that has now arrived, advance
        physics, then publish the (old) state that has now arrived."""
        u = self._cmd_buf.pop(0)
        if self.e.deadzone:
            u = np.where(np.abs(u) < self.e.deadzone, 0.0, u)
        self._applied += self._alpha * (u - self._applied)      # motor lag
        self.scene.step(self._applied)
        self._cmd_buf.append(np.zeros(int(self.scene.model.nu)))
        self._obs_buf.pop(0)
        self._obs_buf.append((self.scene.joint_positions(), self.scene.joint_velocities()))

    def send_command(self, u) -> None:
        u = np.asarray(u, float).reshape(-1)
        self._cmd_buf[-1] = u.copy()          # lands at the far end of the queue

    def read_state(self):
        q, v = self._obs_buf[0]               # the oldest = most-delayed sample
        s = np.concatenate([q, v])
        if self.e.noise_std:
            s = s + self.rng.normal(0.0, self.e.noise_std, s.shape)
        if self.e.bias:
            s = s + self.e.bias
        if self._quat is not None:
            s[self._quat] = quat_normalize(s[self._quat])
        return s[:len(q)].copy(), s[len(q):].copy()

    def close(self) -> None:
        pass


class SerialBridge(HardwareBridge):
    """Transport for a real board: same protocol over a serial port. Requires
    pyserial:  pip install litsim[serial]."""
    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.5):
        import serial                       # imported here: optional extra
        self._ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(1.5)                       # many boards reset on open
        self._nq = self._nv = self._nu = None

    def send_command(self, u) -> None:
        self._ser.write(encode_command(u))

    def read_state(self):
        line = self._ser.readline()
        kind, arr = decode(line)
        if kind != "S":
            raise ValueError(f"expected state, got {kind!r}")
        n = len(arr) // 2
        return arr[:n], arr[n:]

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass
