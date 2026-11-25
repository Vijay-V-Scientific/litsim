"""LitSim - a light MuJoCo simulation, control and task layer.

Everything is imported from the open-source MuJoCo engine plus a thin,
readable wrapper: a Scene (step/reset/state), a robot library (MJCF text
TLP can edit), a control toolbox (linearise, LQR, IK, iLQR) and gym-style
tasks with planners. The browser viewer (viser) is optional and imported
lazily, so `import litsim` stays light on a headless machine:

    import litsim
    env = litsim.make("cartpole-swingup", seed=0)
    report = env.run()          # plans and runs the swing-up
    print(report["success"], report["detail"])

For the viewer:  from litsim import Viewer; Viewer(Scene(...)).start()
"""
from __future__ import annotations

__version__ = "0.1.0"

from .core import Scene, CARTPOLE, ARM, bench, rss_mib
from . import robots
from . import furniture
from . import control
from . import planners
from . import tasks
from .tasks import Task, CartpoleSwingUp, ArmReach, TASKS, CONTROLLERS, make
from .planners import SwingupILQR
from . import hardware
from . import domain
from . import sim2real
from .hardware import (HardwareBridge, LoopbackBridge, SerialBridge,
                       RealWorldEffects)
from .domain import Randomizer, random_world
from .sim2real import design_balance_gain, balance_episode


def __getattr__(name: str):
    """The browser viewer pulls in viser (and its dependency tree). Import it
    only when someone actually asks for it, so the core package stays small."""
    if name == "Viewer":
        from .viewer import Viewer
        return Viewer
    raise AttributeError(f"module 'litsim' has no attribute {name!r}")


__all__ = [
    "Scene", "CARTPOLE", "ARM", "bench", "rss_mib",
    "robots", "furniture", "control", "planners", "tasks",
    "Task", "CartpoleSwingUp", "ArmReach", "TASKS", "CONTROLLERS", "make",
    "SwingupILQR", "Viewer",
    "hardware", "domain", "sim2real",
    "HardwareBridge", "LoopbackBridge", "SerialBridge", "RealWorldEffects",
    "Randomizer", "random_world",
    "design_balance_gain", "balance_episode",
    "__version__",
]
