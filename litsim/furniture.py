"""Articulated furniture for LitSim.

Where ``robots.py`` holds floating robots, this holds *environment*: the doors,
drawers and cabinets the HEARTH humanoid has to open (brief objective 2, "opens
90% of unseen doors, drawers and cabinets").  Each is an MJCF ``<body>``
fragment with one actuated joint — a hinge for doors/cabinet doors, a slide for
drawers — so the policy has something to push or pull against.

Every function takes an object *centre* ``pos=(x, y, z)`` where ``z`` is half
the height (matching ``hearth.scene.types.ObjectConfig``, whose objects rest on
the floor at ``z = height/2``) and a ``yaw`` in degrees, and returns a string
to splice inside a ``<worldbody>``.  The joint is named ``<name>_hinge`` or
``<name>_slide``; a handle ``<site>`` named ``<name>_handle`` marks where to
pull.  ``template_xml``/``load`` wrap a fragment with a floor and a position
servo for standalone testing.

Clearance is deliberate: the moving part must float a few mm clear of every
fixed part (the frame, the floor) so the resting contact does not pin the joint
under friction — a jammed drawer is a broken fixture.  ``GAP`` is that margin.
"""

from __future__ import annotations

from collections.abc import Callable

Vec3 = tuple[float, float, float]

# Plausible masses (kg) for the brief's household scale: reference figures for
# the scaffold, not measurements of a specific product.
_DOOR_KG = 12.0
_DRAWER_KG = 4.0
_CABINET_KG = 25.0
_CAB_DOOR_KG = 6.0

GAP = 0.006  # moving part clear of every fixed part, metres
FLOOR_GAP = 0.003  # a hanging leaf clears the floor by this much


def _fmt(v: Vec3) -> str:
    return f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}"


def door(
    name: str = "door",
    pos: Vec3 = (0.0, 0.0, 1.0),
    yaw: float = 0.0,
    width: float = 0.8,
    height: float = 2.0,
    thickness: float = 0.06,
    opening: str = "left",
    swing: float = 100.0,
) -> str:
    """A door in a frame: two posts + a lintel (fixed) and a hinged leaf.

    Hinged at the ``left`` (or ``right``) post; the leaf swings about the
    vertical axis through ``swing`` degrees.  ``<name>_hinge`` is the joint.
    """
    half_w, half_h = width / 2.0, height / 2.0
    p = 0.05  # post width
    # Posts flush with the assembly edges; the doorway is between their inner
    # faces. Everything below is in door-body (centre) local coordinates.
    dli = -half_w + p  # left post inner face
    dri = half_w - p  # right post inner face
    rng = f"0 {swing:.1f}" if opening == "left" else f"{-swing:.1f} 0"
    # Closed leaf hangs between the post inner faces, GAP clear of both.
    leaf_left = dli + GAP
    leaf_right = dri - GAP
    leaf_len = leaf_right - leaf_left
    # Vertical: above the floor, below the lintel, both by a clearance.
    b = -half_h + FLOOR_GAP
    t = half_h - p - GAP
    leaf_h = (t - b) / 2.0
    leaf_z = (t + b) / 2.0
    # Hinge axis: a butt hinge stands off the leaf face, and the axis must sit
    # OUTSIDE the doorway by at least (post half-depth + leaf half-thickness).
    # If the axis is on the jamb face instead, the leaf's near-edge corner
    # sweeps behind the post and the door jams at theta = atan(GAP / (t/2))
    # (measured: 0.24 rad against the post, actuator saturating at 40 N).
    # Clearest condition from the swept annulus: the leaf's near face sweeps a
    # cylinder of radius `inset`, and the nearest post material is the post
    # corner at sqrt((inset - GAP)^2 + (thickness/2)^2). The corner is clear
    # only if it falls INSIDE that cylinder, i.e.
    #     inset > (GAP^2 + (thickness/2)^2) / (2 * GAP).
    # At GAP 6 mm and a 45 mm leaf that is 45.2 mm, so the old `thickness + GAP`
    # left a 0.7 mm margin and MuJoCo scored a real graze (0.05 mm). A wide-throw
    # hinge is what the trade uses for tight reveals.
    inset = (GAP**2 + (thickness / 2.0) ** 2) / (2.0 * GAP) + 0.010
    if opening == "left":
        hinge_x = leaf_left - inset
        panel_x = (leaf_left + leaf_right) / 2.0 - hinge_x
        handle_x = leaf_right - 0.06 - hinge_x
    else:
        hinge_x = leaf_right + inset
        panel_x = (leaf_left + leaf_right) / 2.0 - hinge_x
        handle_x = leaf_left + 0.06 - hinge_x
    return f"""
    <body name="{name}" pos="{_fmt(pos)}" euler="0 0 {yaw:.4f}">
      <geom name="{name}_postL" type="box" pos="{-half_w + p / 2:.4f} 0 0"
            size="{p / 2:.4f} {thickness / 2:.4f} {half_h:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_postR" type="box" pos="{half_w - p / 2:.4f} 0 0"
            size="{p / 2:.4f} {thickness / 2:.4f} {half_h:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_lintel" type="box" pos="0 0 {half_h - p / 2:.4f}"
            size="{half_w:.4f} {thickness / 2:.4f} {p / 2:.4f}" rgba="0.5 0.5 0.55 1"/>
      <body name="{name}_leaf" pos="{hinge_x:.4f} 0 {leaf_z:.4f}">
        <joint name="{name}_hinge" type="hinge" axis="0 0 1"
               range="{rng}" damping="0.4" armature="0.01"/>
        <geom name="{name}_panel" type="box" pos="{panel_x:.4f} 0 0"
              size="{leaf_len / 2:.4f} {thickness / 2:.4f} {leaf_h:.4f}"
              mass="{_DOOR_KG}" rgba="0.6 0.42 0.24 1" friction="1 0.5 0.03"/>
        <site name="{name}_handle" type="sphere" size="0.02"
              pos="{handle_x:.4f} {thickness / 2 + 0.02:.4f} 0" rgba="0.9 0.8 0.2 1"/>
      </body>
    </body>"""


def drawer(
    name: str = "drawer",
    pos: Vec3 = (0.0, 0.0, 0.5),
    yaw: float = 0.0,
    size: Vec3 = (0.6, 0.5, 0.3),
    travel: float = 0.45,
) -> str:
    """A drawer box that slides out along +x on a ``slide`` joint.

    A fixed carcass (base + two sides + back) guides it; the drawer itself is
    an open box floating ``GAP`` clear of the carcass.  ``<name>_slide`` is the
    joint; the front face carries ``<name>_handle``.
    """
    w, d, h = size
    hw, hd, hh = w / 2.0, d / 2.0, h / 2.0
    wall = 0.02
    # fixed carcass: base, two sides, back (front is the open face at +x)
    carcass = f"""      <geom name="{name}_base" type="box" pos="0 0 {-hh + wall / 2:.4f}"
            size="{hw:.4f} {hd:.4f} {wall / 2:.4f}" rgba="0.45 0.45 0.5 1"/>
      <geom name="{name}_sideL" type="box" pos="0 {-hd + wall / 2:.4f} 0"
            size="{hw:.4f} {wall / 2:.4f} {hh:.4f}" rgba="0.45 0.45 0.5 1"/>
      <geom name="{name}_sideR" type="box" pos="0 {hd - wall / 2:.4f} 0"
            size="{hw:.4f} {wall / 2:.4f} {hh:.4f}" rgba="0.45 0.45 0.5 1"/>
      <geom name="{name}_back" type="box" pos="{-hw + wall / 2:.4f} 0 0"
            size="{wall / 2:.4f} {hd:.4f} {hh:.4f}" rgba="0.45 0.45 0.5 1"/>"""
    # moving drawer: bottom floats GAP above the base, sides GAP inside the walls
    dbz = -hh + wall + GAP + wall / 2.0
    dside = hd - wall - GAP - wall / 2.0
    return f"""
    <body name="{name}" pos="{_fmt(pos)}" euler="0 0 {yaw:.4f}">
{carcass}
      <body name="{name}_box" pos="0 0 0">
        <joint name="{name}_slide" type="slide" axis="1 0 0"
               range="0 {travel:.3f}" damping="0.5" armature="0.01"/>
        <geom name="{name}_floor" type="box" pos="0 0 {dbz:.4f}"
              size="{hw - 2 * wall:.4f} {hd - 2 * wall:.4f} {wall / 2:.4f}"
              mass="{_DRAWER_KG}" rgba="0.7 0.55 0.3 1"/>
        <geom name="{name}_front" type="box" pos="{hw - wall / 2:.4f} 0 0"
              size="{wall / 2:.4f} {hd - 2 * wall:.4f} {hh - 2 * wall:.4f}"
              mass="0.5" rgba="0.7 0.55 0.3 1"/>
        <geom name="{name}_sideA" type="box" pos="{-wall:.4f} {dside:.4f} 0"
              size="{hw - 3 * wall:.4f} {wall / 2:.4f} {hh - 2 * wall:.4f}"
              mass="0.3" rgba="0.7 0.55 0.3 1"/>
        <geom name="{name}_sideB" type="box" pos="{-wall:.4f} {-dside:.4f} 0"
              size="{hw - 3 * wall:.4f} {wall / 2:.4f} {hh - 2 * wall:.4f}"
              mass="0.3" rgba="0.7 0.55 0.3 1"/>
        <site name="{name}_handle" type="capsule"
              fromto="{hw + 0.02:.4f} -0.08 0 {hw + 0.02:.4f} 0.08 0"
              size="0.012" rgba="0.9 0.8 0.2 1"/>
      </body>
    </body>"""


def cabinet(
    name: str = "cabinet",
    pos: Vec3 = (0.0, 0.0, 0.9),
    yaw: float = 0.0,
    size: Vec3 = (0.8, 0.5, 0.9),
    opening: str = "left",
    swing: float = 110.0,
) -> str:
    """A cabinet carcass with a hinged door on its front (+x) face.

    ``<name>_hinge`` is the joint; the door floats ``GAP`` clear of the carcass.
    """
    w, d, h = size
    hw, hd, hh = w / 2.0, d / 2.0, h / 2.0
    wall = 0.02
    # door opening rectangle on the front face, inset and clear of the frame
    db = -(hh - wall) + GAP
    dt = (hh - wall) - GAP
    dleaf_h = (dt - db) / 2.0
    dleaf_z = (dt + db) / 2.0
    y_in = hd - wall - GAP
    if opening == "left":
        hinge_y = y_in
        rng = f"0 {swing:.1f}"
    else:
        hinge_y = -y_in
        rng = f"{-swing:.1f} 0"
    panel_y = 0.0
    return f"""
    <body name="{name}" pos="{_fmt(pos)}" euler="0 0 {yaw:.4f}">
      <geom name="{name}_back" type="box" pos="{-hw + wall / 2:.4f} 0 0"
            size="{wall / 2:.4f} {hd:.4f} {hh:.4f}" rgba="0.5 0.5 0.55 1"
            mass="{_CABINET_KG}"/>
      <geom name="{name}_top" type="box" pos="0 0 {hh - wall / 2:.4f}"
            size="{hw:.4f} {hd:.4f} {wall / 2:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_bot" type="box" pos="0 0 {-hh + wall / 2:.4f}"
            size="{hw:.4f} {hd:.4f} {wall / 2:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_sideA" type="box" pos="0 {-hd + wall / 2:.4f} 0"
            size="{hw - wall:.4f} {wall / 2:.4f} {hh:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_sideB" type="box" pos="0 {hd - wall / 2:.4f} 0"
            size="{hw - wall:.4f} {wall / 2:.4f} {hh:.4f}" rgba="0.5 0.5 0.55 1"/>
      <geom name="{name}_shelf" type="box" pos="{-2 * wall:.4f} 0 0"
            size="{hw - 3 * wall:.4f} {hd - wall:.4f} {wall / 2:.4f}"
            mass="2" rgba="0.5 0.5 0.55 1"/>
      <body name="{name}_door" pos="{hw:.4f} {hinge_y:.4f} {dleaf_z:.4f}">
        <joint name="{name}_hinge" type="hinge" axis="0 0 1"
               range="{rng}" damping="0.4" armature="0.01"/>
        <geom name="{name}_panel" type="box" pos="{-wall:.4f} {panel_y - hinge_y:.4f} 0"
              size="{wall / 2:.4f} {y_in - GAP:.4f} {dleaf_h:.4f}"
              mass="{_CAB_DOOR_KG}" rgba="0.62 0.5 0.34 1" friction="1 0.5 0.03"/>
        <site name="{name}_handle" type="sphere" size="0.02"
              pos="{-2 * wall:.4f} {-(y_in - 0.06) * (1 if opening == "left" else -1):.4f} 0"
              rgba="0.9 0.8 0.2 1"/>
      </body>
    </body>"""


TEMPLATES: dict[str, Callable[[], str]] = {
    "door": lambda: door(),
    "drawer": lambda: drawer(),
    "cabinet": lambda: cabinet(),
}

# Which joint each template drives, and its travel in the joint's own units.
_JOINT = {"door": "hinge", "drawer": "slide", "cabinet": "hinge"}


def _actuator_fragment(name: str) -> str:
    """A position servo with control range = the joint's own travel, so a test
    can command an absolute target (0 = shut, range_hi = fully open)."""
    if name == "drawer":
        return (
            f'    <position name="a_{name}" joint="{name}_slide" kp="400" kv="40" '
            f'ctrlrange="0 0.5" forcerange="-60 60"/>'
        )
    # kv at (near) critical damping for a door leaf: I ~ 3 kg m^2 for a 12 kg
    # leaf, so kv = 2*sqrt(kp * I). kp 40 / kv 4 measured a 1.5 s limit cycle
    # that looked like a jam but was not. 60 N m is a door a robot can push.
    return (
        f'    <position name="a_{name}" joint="{name}_hinge" kp="120" kv="40" '
        f'ctrlrange="-2.1 2.1" forcerange="-60 60"/>'
    )


_WRAP = """
<mujoco model="{name}_test">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.4 0.4 0.45 1"/>
{body}
  </worldbody>
  <actuator>
{actuator}
  </actuator>
</mujoco>
"""


def template_xml(name: str) -> str:
    """Full MJCF for one furniture piece on a floor with a test servo."""
    if name not in TEMPLATES:
        raise KeyError(f"unknown furniture '{name}'. Library: {sorted(TEMPLATES)}")
    return _WRAP.format(
        name=name, body=TEMPLATES[name](), actuator=_actuator_fragment(name)
    )


def load(name: str):
    """Build a LitSim Scene from a furniture name (door / drawer / cabinet)."""
    from .core import Scene

    return Scene(template_xml(name), name)
