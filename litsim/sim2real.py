"""A worked sim-to-real example: design once in clean simulation, deploy on a
robot that lies to you.

The argument LitSim sells is here in one file. A cartpole-balancing LQR gain is
designed on the nominal model, then run - unchanged - through the hardware
bridge against (a) every real-world effect the clean simulator leaves out, and
(b) randomised physical worlds it has never seen. A controller that survives
both is the same controller that survives a real board, because the board is
just one more sample.

Run it:  litsim sim2real
"""
from __future__ import annotations

import math

import numpy as np
import mujoco

from .core import Scene, CARTPOLE
from . import control
from .hardware import LoopbackBridge, RealWorldEffects
from .domain import Randomizer

UP = math.pi          # upright hinge angle in this model (0 = hanging)
HOLD_TOL = math.radians(12.0)


def tilt_from_upright(theta: float) -> float:
    d = ((theta - UP + math.pi) % (2 * math.pi)) - math.pi
    return abs(d)


def design_balance_gain(cart_weight=10.0, pole_weight=100.0,
                        cart_vel=1.0, pole_vel=10.0, r=0.1) -> dict:
    """One LQR gain, designed on the clean nominal model at upright."""
    sc = Scene(CARTPOLE, "design")
    sc.data.qpos[:] = [0.0, UP]
    mujoco.mj_forward(sc.model, sc.data)
    return control.lqr_gain(sc.model, sc.data,
                            q_weight=[cart_weight, pole_weight, cart_vel, pole_vel],
                            r_weight=[r])


def balance_episode(scene: Scene, effects: RealWorldEffects | None = None,
                    K=None, q0=None, seconds: float = 5.0,
                    kick: float = 0.2, kick_at: float = 1.0) -> dict:
    """Balance one scene through the bridge. `scene`'s model may be randomised;
    the controller never sees the difference, only late, laggy, noisy state."""
    q0 = np.array(q0 if q0 is not None else [0.0, UP])
    K = design_balance_gain()["K"] if K is None else K
    scene.data.qpos[:] = q0
    scene.data.qvel[:] = 0.0
    mujoco.mj_forward(scene.model, scene.data)
    br = LoopbackBridge(scene, effects or RealWorldEffects())
    x0 = np.concatenate([q0, np.zeros_like(scene.data.qvel)])
    max_tilt = 0.0
    n = int(seconds / float(scene.model.opt.timestep))
    for i in range(n):
        if kick and i == int(kick_at / scene.model.opt.timestep):
            scene.data.qpos[0] += kick
        q, v = br.read_state()
        x = np.concatenate([q, v]) - x0
        br.send_command(-K @ x)
        br.step()
        max_tilt = max(max_tilt, tilt_from_upright(float(scene.data.qpos[1])))
    end = tilt_from_upright(float(scene.data.qpos[1]))
    return {"max_tilt_deg": math.degrees(max_tilt), "end_deg": math.degrees(end),
            "holds": bool(end < HOLD_TOL)}


EFFECTS_DEMO = {
    "perfect robot        ": RealWorldEffects(),
    "command latency 5 ms ": RealWorldEffects(command_latency=0.005),
    "sensor noise 0.004   ": RealWorldEffects(noise_std=0.004),
    "motor lag 10 ms      ": RealWorldEffects(actuator_lag=0.010),
    "deadzone 0.02        ": RealWorldEffects(deadzone=0.02),
    "all of them together ": RealWorldEffects(command_latency=0.003, actuator_lag=0.006,
 sensor_latency=0.003, noise_std=0.002,
 bias=0.001, deadzone=0.01),
}


def run_demo(seeds: int = 20) -> dict:
    """Print the full sim-to-real argument. Returns a small results dict."""
    sol = design_balance_gain()
    K = sol["K"]
    print(f"designing the gain on the clean nominal model "
          f"(closed-loop max eigenvalue {sol['eig_max']:.3f}, stable={sol['stable']})",
          flush=True)
    print("\n[a] one gain, deployed through the bridge against real-world effects:",
          flush=True)
    all_hold = True
    for label, eff in EFFECTS_DEMO.items():
        r = balance_episode(Scene(CARTPOLE, "robot"), eff, K=K)
        all_hold &= r["holds"]
        print(f"    {label}  end tilt {r['end_deg']:5.1f} deg  -> "
              f"{'HOLDS' if r['holds'] else 'falls'}", flush=True)

    print(f"\n[b] the same gain dropped into {seeds} randomised worlds "
          f"(mass/damping/gain perturbed, effects re-sampled):", flush=True)
    rand = Randomizer(seed=7)
    rng = np.random.default_rng(7)
    wins = 0
    for _ in range(seeds):
        eff = rand.sample_effects(rng)
        scene = Scene(CARTPOLE, "world")
        rand.sample(scene.model, np.random.default_rng(rng.integers(1_000_000_000)))
        if balance_episode(scene, eff, K=K, seconds=4.0)["holds"]:
            wins += 1
    print(f"    {wins}/{seeds} randomised worlds balanced by the one nominal-model gain",
          flush=True)
    return {"effects_all_hold": all_hold, "random_wins": wins, "random_total": seeds,
            "eig_max": sol["eig_max"]}


if __name__ == "__main__":
    run_demo()
