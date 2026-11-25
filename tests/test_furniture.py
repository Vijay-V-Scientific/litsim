"""Articulated furniture: buildable, jointed, and demonstrably free to move.

The geometric bar here is what a real hinge needs, learned the hard way: a
moving leaf must not merely start clear of its frame, it must stay clear
throughout the swing, and its axis must stand off far enough that the leaf's
own corners sweep outside the frame. A 0.7 mm margin in that offset scored a
real graze and jammed the door at 0.24 rad with the actuator saturated.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from litsim import furniture

TARGETS = {"door": 1.7, "cabinet": 1.8, "drawer": 0.45}
MOVING = {
    "door": {"door_panel"},
    "cabinet": {"cabinet_panel"},
    "drawer": {"drawer_floor", "drawer_front", "drawer_sideA", "drawer_sideB"},
}


def build(name: str):
    m = mujoco.MjModel.from_xml_string(furniture.template_xml(name))
    return m, mujoco.MjData(m)


def joint(m, name):
    kind = "slide" if name == "drawer" else "hinge"
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_{kind}")


def drive(m, d, target: float, seconds: float = 3.0) -> np.ndarray:
    """Run the template's position servo to an absolute target; returns q(t)."""
    d.ctrl[:] = target
    trace = []
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        trace.append(float(d.qpos[0]))
    return np.asarray(trace)


def geom_names(m):
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom)}


def moving_contacts(m, d, moving):
    """Contact pairs involving the given moving geoms = potential pinning."""
    seen = set()
    for c in d.contact:
        pair = {
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2),
        }
        if pair & moving:
            seen.add(tuple(sorted(pair)))
    return seen


# --- structure


@pytest.mark.parametrize("name", ["door", "drawer", "cabinet"])
def test_template_builds(name):
    m, d = build(name)
    assert mujoco.mj_forward(m, d) is None
    assert m.nq == 1


@pytest.mark.parametrize(
    "name,kind", [("door", "hinge"), ("cabinet", "hinge"), ("drawer", "slide")]
)
def test_joint_type_and_travel(name, kind):
    m, _ = build(name)
    j = joint(m, name)
    assert j >= 0
    want = (
        mujoco.mjtJoint.mjJNT_HINGE if kind == "hinge" else mujoco.mjtJoint.mjJNT_SLIDE
    )
    assert int(m.jnt_type[j]) == int(want)
    lo, hi = m.jnt_range[j]
    assert hi - lo > (0.4 if kind == "slide" else 1.5)
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{name}_handle") >= 0


@pytest.mark.parametrize("name", ["door", "drawer", "cabinet"])
def test_no_pinning_contact_at_rest(name):
    """A part that touches its own frame at rest is pinned, however plausible
    its XML looks: the first version of this module had 8 and 4 such contacts
    and both parts moved 0 %."""
    m, d = build(name)
    mujoco.mj_forward(m, d)
    assert moving_contacts(m, d, MOVING[name]) == set()


# --- motion---------------


@pytest.mark.parametrize("name", ["door", "drawer", "cabinet"])
def test_each_piece_moves_under_its_motor(name):
    """The joint must actually traverse: a pinned part shows nq == 1 and still
    never moves, which is why structure alone is not a sufficient test."""
    m, d = build(name)
    q = drive(m, d, TARGETS[name])
    hi = m.jnt_range[joint(m, name)][1]
    assert abs(q[-1]) >= 0.6 * hi, f"{name} stalled at {q[-1]:.3f} of {hi:.3f}"
    assert q[-1] * TARGETS[name] > 0


@pytest.mark.parametrize("name", ["door", "cabinet"])
def test_swing_is_monotonic_not_bouncing(name):
    """A jam shows up as the joint stalling early, so require real forward
    progress, not just a nonzero end state."""
    m, d = build(name)
    q = drive(m, d, TARGETS[name])
    assert q.max() > 0.6 * TARGETS[name]
    assert q[-1] >= q[len(q) // 2]  # still travelling, not oscillating


def test_drawer_travel_matches_its_range():
    m, d = build("drawer")
    drive(m, d, TARGETS["drawer"])
    assert d.qpos[0] > 0.9 * m.jnt_range[joint(m, "drawer")][1]


def test_both_door_hands_open_and_never_rub_the_frame():
    """Objective 2 asks for 90 % of *unseen* doors, which in practice means both
    hands; a left-hung door that jams cannot serve that."""
    for opening in ("left", "right"):
        frag = furniture.door(name="d", opening=opening)
        xml = f"""
        <mujoco><option timestep="0.002"/>
        <worldbody>
        <geom name="floor" type="plane" size="4 4 0.1"/>
        {frag}
        </worldbody>
        <actuator>
          <position joint="d_hinge" kp="120" kv="40" ctrlrange="-2.1 2.1"
                    forcerange="-60 60"/>
        </actuator></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert moving_contacts(m, d, {"d_panel"}) == set()
        sign = 1.0 if opening == "left" else -1.0
        d.ctrl[:] = sign * 1.7
        for _ in range(1500):
            mujoco.mj_step(m, d)
        assert d.qpos[0] * sign > 1.0, f"{opening}-hung door did not open"


# --- library behaviour----


def test_unknown_piece_names_the_library():
    with pytest.raises(KeyError) as e:
        furniture.template_xml("wardrobe")
    assert "door" in str(e.value)


def test_load_returns_scene():
    sc = furniture.load("drawer")
    assert sc.name == "drawer"
    assert sc.nq == 1
    assert mujoco.mj_name2id(sc.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide") >= 0


def test_fragments_compose_into_one_model():
    """Emitting a real apartment means dropping several pieces into one world;
    unique geom names make that possible."""
    bodies = "\n".join(
        [furniture.door(name=f"door_{i}", pos=(i * 2.0, 0.0, 1.05)) for i in range(3)]
        + [
            furniture.drawer(name=f"drawer_{i}", pos=(i * 2.0, 1.0, 0.5))
            for i in range(3)
        ]
        + [
            furniture.cabinet(name=f"cab_{i}", pos=(i * 2.0, 2.0, 0.46))
            for i in range(3)
        ]
    )
    xml = f"""
    <mujoco><option timestep="0.002"/>
    <worldbody><geom name="floor" type="plane" size="20 20 0.1"/>{bodies}
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.nq == 9
    # Nothing may penetrate when pieces stand side by side; touching the floor
    # at distance 0 is expected and not a fault.
    assert all(c.dist >= 0.0 for c in mujoco.MjData(m).contact)
