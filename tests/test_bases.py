"""Tests for litsim.bases -- the floating-base and multi-paradigm helpers.

The pure maths (quaternions, attitude error, gravity direction, rotor mixing) is
checked against hand-built numbers. The model-reading code (free-joint detection,
the actuator->joint map, the +1 qpos offset a free base introduces, hover thrust)
is checked against two tiny inline MuJoCo models: a 2-legged free-base thing and
a 4-rotor quadrotor. These build in milliseconds and need no download, so the
suite stays fast and offline; one guarded test loads the real Menagerie go2.
"""
import numpy as np
import pytest
import mujoco

from litsim import bases


def _compile(xml: str):
    return mujoco.MjModel.from_xml_string(xml)


LEGGED_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.05"/>
      <body name="leg1" pos="0.08 0 -0.05">
        <joint name="hip1" type="hinge" axis="0 1 0" range="-2 2" damping="0.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
      </body>
      <body name="leg2" pos="-0.08 0 -0.05">
        <joint name="hip2" type="hinge" axis="0 1 0" range="-2 2" damping="0.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hip1" gear="1" ctrlrange="-10 10"/>
    <motor joint="hip2" gear="1" ctrlrange="-10 10"/>
  </actuator>
</mujoco>"""

QUAD_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02"/>
      <site name="r0" pos=" 0.1  0.1 0"/>
      <site name="r1" pos="-0.1  0.1 0"/>
      <site name="r2" pos="-0.1 -0.1 0"/>
      <site name="r3" pos=" 0.1 -0.1 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor site="r0" gear="0 0 1 0 0  1" ctrlrange="0 5"/>
    <motor site="r1" gear="0 0 1 0 0 -1" ctrlrange="0 5"/>
    <motor site="r2" gear="0 0 1 0 0  1" ctrlrange="0 5"/>
    <motor site="r3" gear="0 0 1 0 0 -1" ctrlrange="0 5"/>
  </actuator>
</mujoco>"""

FIXED_XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <joint name="h" type="hinge"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
    </body>
  </worldbody>
  <actuator><motor joint="h" gear="1"/></actuator>
</mujoco>"""


# ---- free-joint detection--
def test_free_joint_detected_on_legged():
    (qa, va) = bases.find_free_joint(_compile(LEGGED_XML))
    assert (qa, va) == (0, 0)
    assert bases.has_free_base(_compile(LEGGED_XML))


def test_no_free_joint_on_fixed_base():
    m = _compile(FIXED_XML)
    assert bases.find_free_joint(m) is None
    assert not bases.has_free_base(m)


# ---- quaternion + attitude maths-----------
def _axis_angle(axis, a):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * axis])


def test_quat_normalize_zero_returns_identity():
    q = bases.quat_normalize([0, 0, 0, 0])
    assert q == pytest.approx([1, 0, 0, 0])


def test_quat_mul_identity_and_conj_roundtrip():
    q = bases.quat_normalize(_axis_angle([0, 0, 1], 0.7))
    ident = bases._ID
    assert bases.quat_mul(q, ident) == pytest.approx(q)
    assert bases.quat_mul(q, bases.quat_conj(q)) == pytest.approx([1, 0, 0, 0])


def test_attitude_error_zero_when_upright():
    assert bases.attitude_error([1, 0, 0, 0]) == pytest.approx([0, 0, 0], abs=1e-12)


def test_attitude_error_direction_and_magnitude():
    a = 0.1
    q = _axis_angle([1, 0, 0], a)          # tilt about world x
    e = bases.attitude_error(q)
    assert e[0] == pytest.approx(2 * np.sin(a / 2), abs=1e-9)
    assert e[1:] == pytest.approx([0, 0], abs=1e-12)


def test_attitude_error_relative_target():
    # two attitudes 0.2 rad apart about z report ~0.2 rad between them
    q0 = _axis_angle([0, 0, 1], 0.5)
    q1 = _axis_angle([0, 0, 1], 0.7)
    assert np.linalg.norm(bases.attitude_error(q1, q_target=q0)) \
        == pytest.approx(2 * np.sin(0.1), abs=1e-9)


def test_gravity_direction_upright_and_tilted():
    assert bases.gravity_direction([1, 0, 0, 0]) == pytest.approx([0, 0, -1], abs=1e-9)
    # tilt the base +90 deg about y: world gravity now points along body +x
    q = _axis_angle([0, 1, 0], np.pi / 2)
    assert bases.gravity_direction(q) == pytest.approx([1, 0, 0], abs=1e-6)


# ---- actuator <-> joint map + the +1 qpos offset ---------------------------
def test_actuator_map_free_base_offset():
    m = _compile(LEGGED_XML)
    adr = bases.actuator_dofadr(m)
    assert list(adr) == [6, 7]                       # both hinges, after 6 base dofs
    assert bases.leg_ctrl_indices(m, 6, 2) == [0, 1]


def test_actuator_map_site_motors_are_nan():
    m = _compile(QUAD_XML)
    assert np.all(np.isnan(bases.actuator_dofadr(m)))  # rotors drive sites, not joints


def test_jointpd_writes_only_its_slots_with_right_offset():
    m = _compile(LEGGED_XML)
    pd = bases.JointPD(m, [0, 1], kp=5.0, kd=1.0, q_des=np.array([0.3, -0.3]))
    assert list(pd.qadr) == [7, 8]                   # base adds one qpos number
    assert list(pd.vadr) == [6, 7]
    qpos = np.zeros(m.nq); qpos[7] = 0.1; qpos[8] = -0.1
    u = pd.command(qpos, np.zeros(m.nv))
    assert u[0] == pytest.approx(5 * (0.3 - 0.1))
    assert u[1] == pytest.approx(5 * (-0.3 + 0.1))


def test_jointpd_u_limit_clips():
    m = _compile(LEGGED_XML)
    pd = bases.JointPD(m, [0], kp=1000.0, kd=0.0, q_des=np.array([1.0]), u_limit=3.0)
    assert pd.command(np.zeros(m.nq), np.zeros(m.nv))[0] == pytest.approx(3.0)


# ---- rotor mixer (4 inputs -> 6 DOF)-----------------
def test_rotormixer_allocation_reads_real_geometry():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    assert list(mx.lift) == [1, 1, 1, 1]
    # the z-row of A is each rotor's lift; the torque rows are r x F. Sites are
    # at (+-0.1, +-0.1), so roll (tx) must be driven by the +-y rotors and pitch
    # (ty) by the +-x rotors -- read off the model, not an index guess.
    assert mx.A[0] == pytest.approx([1, 1, 1, 1])           # Fz row
    assert mx.A[1] == pytest.approx([0.1, 0.1, -0.1, -0.1])  # tx ~ +y
    assert mx.A[2] == pytest.approx([-0.1, 0.1, 0.1, -0.1])  # ty ~ -x


def test_rotormixer_hover_is_even():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    assert mx.forces(4.0) == pytest.approx([1, 1, 1, 1])    # 4 N over 4 rotors


def test_rotormixer_yaw_uses_reaction_signs():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    # yaw gear alternates +,-,+,-; a yaw command loads the CW pair and unloads
    # the CCW pair. The exact split comes from the allocation matrix's minimum-
    # norm inverse (measured 1.25/0.75, NOT a naive half -- the reaction torques
    # are small next to the arm-length columns, so the inverse does not give half).
    fy = mx.forces(4.0, yaw=1.0)
    assert fy == pytest.approx([1.25, 0.75, 1.25, 0.75])


def test_rotormixer_roll_loads_correct_pair():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    fr = mx.forces(4.0, roll=0.1)       # small roll, stays unclipped
    # +roll = +tx = more lift on the +y rotors (r0,r1), less on r2,r3
    assert fr[0] == pytest.approx(fr[1]) and fr[2] == pytest.approx(fr[3])
    assert fr[0] > 1.0 > fr[2]


def test_rotormixer_saturates_at_ctrlrange():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    assert mx.forces(40.0) == pytest.approx([5, 5, 5, 5])   # ctrlrange upper 5


def test_rotormixer_command_writes_rotor_slots():
    m = _compile(QUAD_XML)
    mx = bases.RotorMixer(m)
    u = mx.command(mx.forces(4.0))
    assert u == pytest.approx([1, 1, 1, 1])


# ---- hover thrust--
def test_hover_thrust_equals_weight():
    m = _compile(QUAD_XML)
    g = abs(m.opt.gravity[2])
    assert bases.hover_thrust(m) == pytest.approx(float(np.sum(m.body_mass)) * g)
    assert bases.hover_thrust(m) > 0


# ---- the loopback bridge must keep the quaternion a quaternion-
def test_bridge_renormalises_quaternion_under_bias():
    from litsim.core import Scene
    from litsim.hardware import LoopbackBridge, RealWorldEffects

    class Wrap:
        def __init__(self, model):
            self.model, self.data = model, mujoco.MjData(model)
            mujoco.mj_forward(model, self.data)
        @property
        def nq(self): return int(self.model.nq)
        @property
        def nu(self): return int(self.model.nu)
        def step(self, action=None, n=1):
            if action is not None: self.data.ctrl[:] = action
            for _ in range(n): mujoco.mj_step(self.model, self.data)
        def joint_positions(self): return self.data.qpos.copy()
        def joint_velocities(self): return self.data.qvel.copy()

    w = Wrap(_compile(LEGGED_XML))
    # A bias big enough to knock the read quaternion off the unit sphere.
    eff = RealWorldEffects(bias=0.2, seed=0)
    with LoopbackBridge(w, eff) as br:
        q, _ = br.read_state()
    n = float(np.linalg.norm(q[3:7]))
    assert n == pytest.approx(1.0, abs=1e-9)


# ---- one real robot, guarded (needs the Menagerie download) ----
def test_go2_real_model_helpers():
    pytest.importorskip("mujoco_menagerie")
    import mujoco_menagerie as mm
    try:
        m = mm.load("unitree_go2")
    except Exception:
        pytest.skip("could not download unitree_go2")
    qa, va = bases.find_free_joint(m)
    assert (qa, va) == (0, 0)
    assert bases.leg_ctrl_indices(m, 6, 12) == list(range(12))
    # leg joints live one qpos index past their dof index (the free-base offset)
    adr = bases.actuator_dofadr(m)
    for i in range(12):
        jid = int(m.actuator_trnid[i, 0])
        assert m.jnt_qposadr[jid] == m.jnt_dofadr[jid] + 1
