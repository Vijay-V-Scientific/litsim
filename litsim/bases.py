"""Floating-base and multi-paradigm helpers.

LitSim started on fixed-base serial arms (nq == nv): every joint is an actuated
hinge and the controller resolves a Cartesian target into joint torques. Real
legged and flying robots break that assumption in three ways this module fixes:

* **Free base.** A quadruped, humanoid or quadrotor carries a ``<freejoint>``:
  its state starts with 7 numbers (xyz + a unit quaternion) and 6 velocities
  (linear + angular), and only the *rest* of the joints are actuated. You cannot
  read the base's orientation from ``qpos[3:7]`` directly -- it is a quaternion
  (MuJoCo order w, x, y, z) and must stay unit-norm.
* **Torque actuators.** A go2 or g1 drive leg joints with bare ``<motor>``s
  (gear 1, no servo gains), so the command *is* the joint torque and there is no
  position servo holding gravity. A proportional-derivative law on the joints
  supplies the stiffness the servo used to.
* **Rotor mixing.** A quadrotor has four ``<motor>``s coupled through a site,
  producing an upward thrust plus a yaw reaction each; six degrees of freedom are
  driven by four inputs, so attitude and altitude are entangled and must be mixed
  together, not solved independently.

Everything here reads the real MuJoCo model arrays -- it never assumes which
robot or how many legs. The primitives are unit-tested in tests/test_bases.py.
"""
from __future__ import annotations

import numpy as np
import mujoco


# ---- free joint
def find_free_joint(model):
    """(qpos_addr, qvel_addr) of the root free joint, or None if the model is
    fixed-base. Detected from jnt_type, never from a hard-coded offset."""
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
    return None


def has_free_base(model) -> bool:
    return find_free_joint(model) is not None


# ---- quaternion maths (MuJoCo order: w, x, y, z) ---------------------------
_ID = np.array([1.0, 0.0, 0.0, 0.0])


def quat_normalize(q):
    q = np.asarray(q, float).reshape(4)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else _ID.copy()


def quat_conj(q):
    w, x, y, z = quat_normalize(q)
    return np.array([w, -x, -y, -z])


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_rotate(q, v):
    """Rotate vector v by quaternion q (world frame <- body)."""
    q = quat_normalize(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R @ np.asarray(v, float)


def attitude_error(q, q_target=None):
    """3-vector pointing along the axis that rotates q_target onto q, magnitude
    2*sin(half-angle). Zero when upright (or when q matches q_target). The right
    thing to feed a PD that levels the base. If q_target is None, the target is
    upright."""
    q = quat_normalize(q)
    if q_target is None:
        qe = q.copy()
    else:
        qe = quat_mul(quat_conj(q_target), q)
    if qe[0] < 0:
        qe = -qe
    return 2.0 * qe[1:4]


def gravity_direction(q):
    """Unit vector of gravity expressed in the base frame (body Z tilt). For a
    perfectly upright base this is [0, 0, -1]."""
    return quat_rotate(quat_conj(q), np.array([0.0, 0.0, -1.0]))


# ---- actuator <-> joint map
def actuator_dofadr(model):
    """For each actuator, the nv-index (dof address) it drives through a joint
    (mjTRN_JOINT); NaN for actuators that drive a body/site (e.g. rotors).
    This is how a torque PD knows *which* joint each ctrl entry commands."""
    adr = np.full(model.nu, np.nan)
    for i in range(model.nu):
        if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            jid = int(model.actuator_trnid[i, 0])
            adr[i] = model.jnt_dofadr[jid]
    return adr


def joint_ctrl_index(model, dofadr):
    """ctrl index that commands the actuated joint whose dof is `dofadr`, or
    None. For the common 1:1 serial-of-torque-motors case this maps a leg joint
    straight to its motor."""
    map_ = actuator_dofadr(model)
    hits = np.where(map_ == dofadr)[0]
    return int(hits[0]) if hits.size else None


def leg_ctrl_indices(model, qpos_free, nleg):
    """Sorted ctrl indices whose actuated dof lie in the leg block
    [qpos_free : qpos_free + nleg] (the joints after the free base). For the go2
    this is all 12 leg motors in order."""
    map_ = actuator_dofadr(model)
    idx = [i for i in range(model.nu)
           if np.isfinite(map_[i]) and qpos_free <= map_[i] < qpos_free + nleg]
    return sorted(idx)


# ---- torque PD (the thing a position servo used to do) --------------------
class JointPD:
    """Proportional-derivative torque on a chosen set of actuated joints.

    For a robot whose actuators are bare torque motors there is no internal
    position servo, so to hold a posture against gravity you command
        u = kp (q_des - q) - kd qdot
    through the motors. Only the selected ctrl slots are written; the rest of the
    command vector is left at u_rest (e.g. an idle rotor set for a legged robot
    with no rotors: just zeros).
    """
    def __init__(self, model, ctrl_index, kp, kd, q_des=None, u_limit=None):
        self.model = model
        self.ci = np.asarray(ctrl_index, int)
        self.kp = np.broadcast_to(np.asarray(kp, float), (len(self.ci),)).copy()
        self.kd = np.broadcast_to(np.asarray(kd, float), (len(self.ci),)).copy()
        # Position and velocity of an actuated joint live at DIFFERENT indices
        # when the robot has a free base: qpos carries xyz+quat (7 numbers) for
        # the base while qvel carries lin+ang (6), so from the first hinge on,
        # qposadr = dofadr + 1. Reading both at dofadr works for a fixed-base arm
        # (where they coincide) but shifts every joint by one on a legged or
        # flying robot -- the wrong posture, and a sagging stance. Compute both.
        self.qadr = np.zeros(len(self.ci), int)
        self.vadr = np.zeros(len(self.ci), int)
        for k, i in enumerate(self.ci):
            jid = int(model.actuator_trnid[i, 0])
            self.qadr[k] = model.jnt_qposadr[jid]
            self.vadr[k] = model.jnt_dofadr[jid]
        self.q_des = (None if q_des is None
                      else np.asarray(q_des, float).copy())
        self.u_limit = u_limit

    def set_posture(self, q_des):
        self.q_des = np.asarray(q_des, float).copy()

    def torque(self, qpos, qvel):
        q = np.asarray(qpos)[self.qadr]
        v = np.asarray(qvel)[self.vadr]
        if self.q_des is None:
            raise ValueError("JointPD has no posture set (pass q_des or set())")
        u = self.kp * (self.q_des - q) - self.kd * v
        if self.u_limit is not None:
            u = np.clip(u, -self.u_limit, self.u_limit)
        return u

    def command(self, qpos, qvel, u_rest=None):
        """Full nu-length ctrl vector: this PD on its slots, u_rest elsewhere."""
        nu = int(self.model.nu)
        out = np.zeros(nu) if u_rest is None else np.asarray(u_rest, float).copy()
        out[self.ci] = self.torque(qpos, qvel)
        return out


# ---- rotor mixer (4 inputs -> 6 DOF)------
class RotorMixer:
    """Thrust + attitude command mixed to four rotor forces for a quadrotor.

    A quadrotor drives six degrees of freedom with four rotor thrusts. LitSim
    asks each robot what geometry its rotors really have (which way each motor
    lifts, and the sign of its yaw reaction, both read from actuator_gear) and
    mixes:

        f_i = base_thrust + roll*armx_i + pitch*army_i + yaw*sign_i

    base_thrust holds altitude; roll/pitch tilts the net force to move; yaw is the
    differential of the reaction torques. Output is clipped to each motor's real
    ctrlrange, so a saturated rotor is honest (this is where a quad can't climb
    because it lacks thrust authority).
    """
    def __init__(self, model, rotor_index=None):
        self.model = model
        if rotor_index is None:
            rotor_index = np.arange(model.nu)
        self.ci = np.asarray(rotor_index, int)
        self.n = len(self.ci)
        gear = model.actuator_gear[self.ci, :]          # (n, 6): body F_xyz, T_xyz
        # Each rotor applies, per unit command, a body-frame force gear[:3] at
        # its site offset r, plus a pure reaction torque gear[3:6]. The wrench it
        # contributes to the free base (about the body origin) is therefore
        #     linear = gear[:3],     torque = r x gear[:3] + gear[3:6].
        # We read r off the model -- never a hard-coded rotor layout.
        r = np.zeros((self.n, 3))
        for k, i in enumerate(self.ci):
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_SITE:
                sid = int(model.actuator_trnid[i, 0])
                b = int(model.site_bodyid[sid])
                # at the design (identity base) pose world axes == body axes, so
                # the site offset from the parent body is its world position
                # minus the body origin.
                r[k] = model.site_pos[sid] - model.body_pos[b]
        torque = np.cross(r, gear[:, :3]) + gear[:, 3:6]
        self.lift = gear[:, 2].copy()                    # body-z lift per unit
        # Allocation matrix A (4, n): rows = [Fz, tx, ty, tz]; column k is the
        # body wrench one unit of rotor k produces. The mixer is a (pseudo)
        # inverse of this, so the commanded torques are in real newton-metres
        # and the arm lengths / yaw reactions are folded in by construction --
        # not guessed from an index pattern (a guessed layout gives pitch with
        # the wrong sign on a real X-frame, the classic "flips on throttle" bug).
        self.A = np.stack([gear[:, 2], torque[:, 0], torque[:, 1], torque[:, 2]])
        self.Ainv = np.linalg.pinv(self.A)               # (n, 4)
        self.lo = model.actuator_ctrlrange[self.ci, 0].copy()
        self.hi = model.actuator_ctrlrange[self.ci, 1].copy()

    def forces(self, lift, roll=0.0, pitch=0.0, yaw=0.0):
        """lift = total body-z thrust (N, usually the robot weight); roll/pitch/
        yaw are body torque commands (Nm). Returns the per-rotor force vector,
        clipped to each motor's real ctrlrange so a saturated rotor is honest
        (this is where a quad cannot climb because it lacks thrust authority)."""
        f = self.Ainv @ np.array([float(lift), float(roll), float(pitch),
 float(yaw)])
        return np.clip(f, self.lo, self.hi)

    def command(self, forces, u_rest=None):
        nu = int(self.model.nu)
        out = np.zeros(nu) if u_rest is None else np.asarray(u_rest, float).copy()
        out[self.ci] = forces
        return out


def hover_thrust(model) -> float:
    """Total thrust (N) to hold a free-base robot against gravity, read off the
    masses and gravity vector. With domain randomisation of mass this is exactly
    the quantity that changes between worlds -- the controller must find it, not
    be told it."""
    g = abs(float(model.opt.gravity[2]))
    return float(np.sum(model.body_mass)) * g


# ---- body-pose <-> posture map and balance control
def pose_jacobian(settle_from_posture, q_stance_leg, n_leg, eps=0.02):
    """Linear map J[3, n_leg] = d[body_z, roll, pitch] / d[leg_posture], estimated
    by nudging each leg joint's *posture target* and reading where the stance
    settles (gravity droop included). LitSim already linearises fixed-base arms
    numerically (control.numeric_linearise); this does the same for a
    floating-base stance, so balance control needs no hand-derived link geometry
    and works on any legged model.

    `settle_from_posture(posterure_vec) -> [z, roll, pitch]` must command the legs
    to hold the given posture and return the body pose after settling. Returns J
    with J[:, j] the response to posture dof j. roll/pitch are the x,y parts of
    attitude_error (axis-angle/2 imaginary part)."""
    p0 = np.asarray(settle_from_posture(np.asarray(q_stance_leg, float)))
    J = np.zeros((3, n_leg))
    for j in range(n_leg):
        p = np.asarray(q_stance_leg, float).copy()
        p[j] += eps
        pp = np.asarray(settle_from_posture(p))
        J[:, j] = (pp - p0) / eps
    return J


class BalanceController:
    """Outer balance loop for a standing legged robot on a torque actuation
    stack. Combines a joint PD (inner, holds the legs' posture) with a body-pose
    term (outer) that modulates that posture to hold a target height and keep the
    base level, with an integral that removes the steady droop gravity and
    actuator-gain error leave behind.

    Why it matters for sim-to-real: a PD on joint posture alone cannot hold body
    height when the real hardware is heavier than the model or its motors deliver
    less torque than commanded -- those errors show up as a standing robot slowly
    sagging, exactly the way the payload-tipped arm sagged. The pose Jacobian
    turns a measured height/tilt error into the leg correction that removes it;
    the integral guarantees zero steady error without needing to know the mass.
    """
    def __init__(self, model, leg_ci, kp, kd, q_stance_leg,
                 z_des, kp_z=80.0, ki_z=40.0, kv_z=12.0,
                 kp_tilt=40.0, kd_tilt=6.0, u_limit=45.0,
                 eps=0.02, settle_steps=120, corr_limit=0.08,
                 integral_limit=0.06, damping=0.3, tilt_priority=0.12):
        self.model = model
        self.leg_ci = np.asarray(leg_ci, int)
        # joint addresses for the leg joints this controller steers (via their
        # actuators), so it can nudge and read the same posture consistently
        self.qadr = np.array([model.jnt_qposadr[int(model.actuator_trnid[i, 0])]
                              for i in self.leg_ci])
        self.vadr = np.array([model.jnt_dofadr[int(model.actuator_trnid[i, 0])]
                             for i in self.leg_ci])
        self.n = len(self.leg_ci)
        self.kp = float(kp); self.kd = float(kd)
        self.q_stance = np.asarray(q_stance_leg, float).copy()
        self.z_des = float(z_des)
        self.kp_z = kp_z; self.ki_z = ki_z; self.kv_z = kv_z
        self.kp_tilt = kp_tilt; self.kd_tilt = kd_tilt
        self.u_limit = u_limit
        self._Kp = np.array([kp_z, kp_tilt, kp_tilt])
        self._Kd = np.array([kv_z, kd_tilt, kd_tilt])
        self._Ki = np.array([ki_z, ki_z, ki_z])
        # inner PD gains as a function for settling during jacobian estimation
        kp_v, kd_v = self.kp, self.kd
        qadr, vadr = self.qadr, self.vadr
        ci = self.leg_ci
        self._posture = self.q_stance.copy()

        def settle_from_posture(posterure):
            """Command the legs to hold `posture` and let the stance settle from
            the model's own home configuration; report the settled body pose.
            Used only at construction, on the nominal model, to measure how much
            each leg joint moves the body. Gravity droop is folded into the map."""
            d = mujoco.MjData(model)
            d.qpos[:] = model.key_qpos[0]
            d.qvel[:] = 0.0
            for _ in range(settle_steps):
                q = d.qpos; v = d.qvel
                d.ctrl[:] = 0.0
                d.ctrl[ci] = np.clip(kp_v * (posterure - q[qadr]) - kd_v * v[vadr],
 -u_limit, u_limit)
                mujoco.mj_step(model, d)
            at = attitude_error(d.qpos[3:7])
            return np.array([d.qpos[2], at[0], at[1]])

        self.J = pose_jacobian(settle_from_posture, self.q_stance, self.n, eps=eps)
        # Damped least-squares inverse, NOT a plain pinv. The 3x12 posture
        # Jacobian is under-constrained and its weakest singular direction is
        # mostly a tilt mode; a pinv divides by that tiny singular value and
        # amplifies tilt errors ~10x, which tips the stance over. Damping caps
        # the gain in weak directions: corr = J^T (J J^T + lam^2 I)^-1 (pose cmd).
        JJT = self.J @ self.J.T + (damping ** 2) * np.eye(3)
        self._Jp = self.J.T @ np.linalg.inv(JJT)
        self._it = np.zeros(3)
        self._integ_limit = integral_limit
        self._corr_limit = corr_limit
        self.tilt_priority = tilt_priority

    def _pose_error(self, qpos, qvel):
        """e = target - measured pose; ev = de/dt. Pose is [height, roll, pitch]
        where roll/pitch are the x,y components of the attitude error. The rate
        of a small attitude error is the body angular velocity (qvel[3:6])."""
        tilt = attitude_error(qpos[3:7])
        e = np.array([self.z_des - qpos[2], tilt[0], tilt[1]])
        # Rate of the error. Height: de_z/dt = -v_z. Tilt: because attitude_error
        # is the *negative* log map (-log q), d tilt/dt = -gyro/2, so the tilt
        # error rate is the NEGATIVE body angular velocity. Getting this sign
        # right is what turns the tilt derivative into damping rather than
        # positive feedback that drives the stance over (the factor 1/2 is
        # absorbed into kd_tilt).
        ev = np.array([-qvel[2], -qvel[3], -qvel[4]])
        return e, ev

    def posture(self, qpos, qvel, dt, use_integral=True):
        e, ev = self._pose_error(qpos, qvel)
        # Attitude priority. On a real quadruped a tip the controller does not
        # catch becomes a fall, and driving height harder while tilted pushes the
        # stance further off balance (the height and tilt directions are not
        # decoupled through the under-constrained Jacobian). So once the body is
        # tipping past tilt_priority rad, drop the height error entirely: every
        # leg command goes to righting the robot first, and the height integral
        # freezes too (e[0]=0), so it cannot wind up while off-balance.
        if np.hypot(e[1], e[2]) > self.tilt_priority:
            e[0] = 0.0
        # P (+ gentle D) on the pose error through the damped inverse, plus an
        # anti-windup integral that removes steady droop. The inner joint PD
        # supplies the damping, so this outer loop stays gentle: the correction
        # is bounded to a small posture change to keep the stance from thrashing.
        corr = self._Jp @ (self._Kp * e + self._Kd * ev)
        if use_integral:
            self._it += e * dt
            self._it = np.clip(self._it, -self._integ_limit, self._integ_limit)
            corr += self._Jp @ (self._Ki * self._it)
        corr = np.clip(corr, -self._corr_limit, self._corr_limit)
        return self.q_stance + corr

    def command(self, qpos, qvel, dt, use_integral=True):
        self._posture = self.posture(qpos, qvel, dt, use_integral)
        q = np.asarray(qpos)[self.qadr]
        v = np.asarray(qvel)[self.vadr]
        out = np.zeros(self.model.nu)
        out[self.leg_ci] = np.clip(
            self.kp * (self._posture - q) - self.kd * v, -self.u_limit, self.u_limit)
        return out
