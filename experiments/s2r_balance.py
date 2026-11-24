"""Balance the cartpole THROUGH the bridge, across worlds that differ from the
one the gain was designed on. The same u = -K[x-x0] that holds the pole in a
clean sim must still hold it when the command arrives late, the motor lags,
and the sensors lie."""
import sys
sys.path.insert(0, ".")
import math
import numpy as np
import mujoco
from litsim.core import Scene, CARTPOLE
from litsim import control
from litsim.hardware import LoopbackBridge, RealWorldEffects

UP = math.pi   # upright hinge angle (hanging is 0 in this model)


def design_gain():
    sc = Scene(CARTPOLE, "design")
    sc.data.qpos[:] = [0.0, UP]
    mujoco.mj_forward(sc.model, sc.data)
    # weight the pole strongly, the cart loosely, control cost real
    return control.lqr_gain(sc.model, sc.data,
                            q_weight=[10.0, 100.0, 1.0, 10.0], r_weight=[0.1])


def tilt(deg=False):
    def off(sc):
        th = float(sc.data.qpos[1])
        # wrapped distance from upright
        d = ((th - UP + math.pi) % (2*math.pi)) - math.pi
        return abs(d)
    return off


def balance(effects, seconds=5.0, K=None, kick=0.2):
    """One episode: a real robot (loopback) with a disturbance at t=1s."""
    sc = Scene(CARTPOLE, "robot")
    sc.data.qpos[:] = [0.0, UP]
    sc.data.qvel[:] = 0.0
    mujoco.mj_forward(sc.model, sc.data)
    K = (K or design_gain())["K"]
    q0 = np.array([0.0, UP])
    br = LoopbackBridge(sc, effects)
    off = tilt()
    max_tilt = 0.0
    n = int(seconds / float(sc.model.opt.timestep))
    for i in range(n):
        if i == 100:
            sc.data.qpos[0] += kick          # shove the cart
        q, v = br.read_state()
        x = np.concatenate([q, v]) - np.concatenate([q0, np.zeros(len(v))])
        br.send_command(-K @ x)
        br.step()
        max_tilt = max(max_tilt, off(sc))
    return max_tilt, off(sc)


print("gain designed on the nominal model (stable=%s)" % design_gain()["stable"], flush=True)
cases = {
    "perfect robot        ": RealWorldEffects(),
    "command latency 5 ms ": RealWorldEffects(command_latency=0.005),
    "sensor noise 0.004   ": RealWorldEffects(noise_std=0.004),
    "motor lag 10 ms      ": RealWorldEffects(actuator_lag=0.010),
    "deadzone 0.02        ": RealWorldEffects(deadzone=0.02),
    "ALL of them together ": RealWorldEffects(command_latency=0.003, actuator_lag=0.006,
 sensor_latency=0.003, noise_std=0.002,
 bias=0.001, deadzone=0.01),
}
for label, eff in cases.items():
    m, end = balance(eff)
    ok = "HOLDS" if end < math.radians(12) else "falls"
    print("  %s  max tilt %6.1f deg  end %6.1f deg  -> %s"
          % (label, math.degrees(m), math.degrees(end), ok), flush=True)
