"""Domain randomisation: make the simulator less trustworthy, on purpose.

A controller that only works on the one model you tuned it on is not ready for
hardware - it memorised that model. Domain randomisation samples a new physical
world every episode (masses, damping, actuator gain, timestep) plus the real-
world effects from hardware.RealWorldEffects, and asks: does the SAME controller
still work across all of them? If yes, the real robot - which is just one more
sample from that distribution - probably works too.

Every randomiser works on a MuJoCo MjModel in place and is reversible (store
the nominal array, restore it), so one model instance can spawn thousands of
worlds without reloading."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hardware import RealWorldEffects


@dataclass
class Randomizer:
    """Ranges are MULTIPLICTIVE for masses/gains (relative uncertainty) and
    additive where noted. 0.9-1.1 means +-10%. A range of (1,1) leaves that
    quantity alone."""
    mass: tuple[float, float] = (0.8, 1.2)        # every body mass
    damping: tuple[float, float] = (0.5, 2.0)     # every joint's dof damping
    gain: tuple[float, float] = (0.8, 1.2)        # every actuator's gear (force per ctrl)
    timestep: tuple[float, float] = (0.8, 1.2)    # solver dt (integration error)
    frictionloss: float = 0.0                     # added coulomb friction (Nm) per joint, additive
    seed: int = 0

    def sample(self, model, rng: np.random.Generator | None = None) -> dict:
        """Perturb `model` in place; return the exact factors drawn, so a run
        is reproducible and can be reported."""
        rng = rng or np.random.default_rng(self.seed)
        f = {
            "mass": float(rng.uniform(*self.mass)),
            "damping": float(rng.uniform(*self.damping)),
            "gain": float(rng.uniform(*self.gain)),
            "timestep": float(rng.uniform(*self.timestep)),
            "frictionloss": float(rng.uniform(-self.frictionloss, self.frictionloss))
                            if self.frictionloss else 0.0,
        }
        model.body_mass *= f["mass"]
        model.dof_damping *= f["damping"]
        model.actuator_gear[:, 0] *= f["gain"]
        model.opt.timestep *= f["timestep"]
        if f["frictionloss"]:
            model.dof_frictionloss += abs(f["frictionloss"])
        return f

    def sample_effects(self, rng: np.random.Generator | None = None) -> RealWorldEffects:
        """A sample of the real-world-effects distribution. Concrete, plausible
        for a small desktop robot: comms and sensor delays of a few ms, motor
        lag ~ a few ms, sensor noise a couple of counts, and static friction."""
        rng = rng or np.random.default_rng(self.seed)
        return RealWorldEffects(
            command_latency=float(rng.uniform(0.0, 0.005)),
            actuator_lag=float(rng.uniform(0.0, 0.010)),
            sensor_latency=float(rng.uniform(0.0, 0.005)),
            noise_std=float(rng.uniform(0.0, 0.004)),
            bias=float(rng.uniform(-0.002, 0.002)),
            deadzone=float(rng.uniform(0.0, 0.02)),
            seed=int(rng.integers(0, 1_000_000)),
        )


def random_world(name: str, rng: np.random.Generator, rand: Randomizer,
                 model_template: str, effects_pool=None):
    """Convenience for an experiment: fresh clean scene, one randomised world.
    Returns (scene, factors, effects)."""
    from .core import Scene
    import mujoco
    scene = Scene(model_template, name)
    factors = rand.sample(scene.model, rng)
    effects = effects_pool(rng) if effects_pool else rand.sample_effects(rng)
    return scene, factors, effects
