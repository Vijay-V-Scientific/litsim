"""The full sim-to-real trial: ONE controller (designed on the nominal model,
talking through the bridge) is dropped into 20 randomised worlds it has never
seen. This is the argument for the product: hardware is just world #21."""
import sys
sys.path.insert(0, ".")
import math
import numpy as np
import mujoco
from litsim.core import Scene, CARTPOLE
from litsim import control
from litsim.hardware import LoopbackBridge
from litsim.domain import Randomizer
from experiments.s2r_balance import design_gain, tilt, balance

K = design_gain()
rand = Randomizer(seed=7)
rng = np.random.default_rng(7)

wins = 0
print("dropping ONE controller into 20 unseen worlds:", flush=True)
for trial in range(20):
    # randomise BOTH the physics and the real-world effects
    eff = rand.sample_effects(rng)
    # balance() builds a clean scene; patch its model with a random draw first
    import experiments.s2r_balance as B
    orig = B.Scene
    class RS(Scene):
        def __init__(self, xml, name="s"):
            super().__init__(xml, name)
            rand.sample(self.model, np.random.default_rng(rng.integers(1e9)))
    B.Scene = RS
    m, end = balance(eff, seconds=4.0, K=K)
    B.Scene = orig
    ok = end < math.radians(12)
    wins += ok
    print("  world %2d  mass/damp/gain perturbed, "
          "cmd %.0fms lag %.0fms noise %.4f  -> %s"
          % (trial, eff.command_latency*1e3, eff.actuator_lag*1e3,
             eff.noise_std, "HOLDS" if ok else "falls"), flush=True)
print("=== %d/20 randomised worlds balanced by the one nominal-model gain ===" % wins)
