"""Tests for the joint-space sampling planner and its MuJoCo collision oracle.
Headless; the planner is exercised on the real ARM model so the geometry it
checks against is the same model the controller executes."""
import numpy as np
import pytest

from litsim.core import Scene, ARM
from litsim.control import ik_solve
from litsim.planners import JointSpaceRRT, SceneCollision

EE = "ee"
CHAIN = ("link1", "link2", "link3")


def _arm(name):
    return Scene(ARM, name)


def test_scene_collision_flags_in_and_out():
    # arm fully extended along +x at q=[0,0,0]; a box out there must register.
    ext = _arm("ext")
    ext.data.qpos[:] = 0.0
    import mujoco
    mujoco.mj_forward(ext.model, ext.data)
    ee = ext.site_pos(EE).copy()
    box = ((ee[0] - 0.05, ee[1] - 0.05, ee[2] - 0.05),
           (ee[0] + 0.05, ee[1] + 0.05, ee[2] + 0.05))
    collide = SceneCollision(_arm("c1"), [box], CHAIN, EE, margin=0.03)
    assert collide(np.zeros(3)) is True or collide(np.zeros(3))  # extended hits
    # fold the arm up high where the box cannot reach -> clear
    folded = np.array([0.0, 1.4, -1.4])
    assert not collide(folded)


def test_rrt_routes_around_obstacle_the_straight_line_hits():
    q0 = ik_solve(_arm("ik0").model, _arm("ik0").data, EE, (0.40, 0.15, 0.33))[0]
    a2 = _arm("ik1")
    qg = ik_solve(a2.model, a2.data, EE, (0.40, -0.15, 0.33))[0]
    box = ((0.30, -0.06, 0.24), (0.50, 0.06, 0.40))

    straight = SceneCollision(_arm("st"), [box], CHAIN, EE, 0.035)
    hits = sum(1 for t in np.linspace(0, 1, 40)
               if straight(q0 + (qg - q0) * t))
    assert hits > 5, "geometry no longer forces a detour"

    collide = SceneCollision(_arm("pl"), [box], CHAIN, EE, 0.035)
    rrt = JointSpaceRRT(_arm("b").model.jnt_range.copy(), collide,
                        step=0.3, goal_bias=0.15, max_iter=8000,
                        seg_samples=8, seed=2)
    path = rrt.plan(q0, qg)
    assert path is not None
    # starts at q0, ends at q_goal
    assert np.allclose(path[0], q0)
    assert np.allclose(path[-1], qg)
    # every waypoint is genuinely collision-free (re-checked, not trusted)
    recheck = SceneCollision(_arm("rc"), [box], CHAIN, EE, 0.035)
    assert not any(recheck(q) for q in path)


def test_rrt_returns_none_when_goal_is_in_collision():
    q0 = np.array([0.0, 0.6, 0.3])
    # a box that swallows all of space -> both endpoints in collision
    everywhere = ((-10, -10, -10), (10, 10, 10))
    collide = SceneCollision(_arm("all"), [everywhere], CHAIN, EE, 0.0)
    rrt = JointSpaceRRT(_arm("b2").model.jnt_range.copy(), collide, seed=0)
    assert rrt.plan(q0, np.array([0.2, 0.2, 0.2])) is None
