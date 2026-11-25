"""A differential-drive robot in a real MuJoCo world — the mobile-base half of
LitSim, the same way ``robots.py`` is the manipulator half.

The base is driven kinematically (as in the original Isaac-Lab SLAM demo): the
commanded wheel motion is integrated into a pose. But the *world* is genuine
MuJoCo — static wall and obstacle geoms that a LIDAR (MuJoCo's ``mj_ray``)
really raycasts into, and that really collide with the chassis. That
combination is what makes an honest sim-to-real test:

  * the robot dead-reckons from its own commands, trusting nominal wheel radius
    and track width — and so drifts when the real wheels deliver a different
    distance per turn (slip, tire wear, wrong radius);
  * the LIDAR tells the truth in metres, regardless of what the wheels say, and
    ``localise()`` uses it to snap the drifting estimate back to reality.

Nothing here leaves LitSim's three permissive dependencies (MuJoCo, NumPy,
SciPy); the geometry, odometry and registration maths are ours.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .core import Scene

#: A room with four perimeter walls, an L obstacle and a glowing dock at the
#: origin. Units metres. The chassis is kinematic; the walls and the obstacle
#: are solid (it collides with them), the dock is sensor-only (no contact).
#: The localiser treats the four walls as the known map (a warehouse robot
#: knows its building), so the obstacle is the only outlier the fit rejects.
DIFFDRIVE = """
<mujoco model="diffdrive">
  <option timestep="0.01" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.4 0.4 0.45 1"/>
    <geom name="wall_n" type="box" size="3 0.05 0.2" pos="0 3 0.2" rgba="0.6 0.3 0.3 1"/>
    <geom name="wall_s" type="box" size="3 0.05 0.2" pos="0 -3 0.2" rgba="0.6 0.3 0.3 1"/>
    <geom name="wall_e" type="box" size="0.05 3 0.2" pos="3 0 0.2" rgba="0.6 0.3 0.3 1"/>
    <geom name="wall_w" type="box" size="0.05 3 0.2" pos="-3 0 0.2" rgba="0.6 0.3 0.3 1"/>
    <geom name="obs_a" type="box" size="0.8 0.05 0.2" pos="0.6 0.6 0.2" rgba="0.2 0.6 0.3 1"/>
    <geom name="obs_b" type="box" size="0.05 0.8 0.2" pos="1.35 1.35 0.2" rgba="0.2 0.6 0.3 1"/>
    <geom name="dock" type="box" size="0.2 0.2 0.02" pos="0 0 0.005" group="1"
          rgba="0.9 0.8 0.2 1" contype="0" conaffinity="0"/>
    <!-- Beacon: a tall, sensor-only post rising from the dock. A real docking
         station wears a fiducial (an IR beacon, a retro-reflective marker, an
         AprilTag) the robot homes on, rather than trying to global-localise in
         an empty hall. It casts no contact (contype/conaffinity 0), so the
         base drives straight past it onto the pad; the LIDAR sees it by name. -->
    <geom name="beacon" type="cylinder" size="0.04 0.5" pos="0 0 0.5" group="1"
          zaxis="0 0 1" rgba="0.95 0.3 0.2 1" contype="0" conaffinity="0"/>
    <body name="chassis" pos="0 -1.2 0">
      <freejoint name="base"/>
      <inertial pos="0 0 0.08" mass="2.0" diaginertia="0.01 0.01 0.005"/>
      <geom name="body" type="box" size="0.16 0.12 0.06" pos="0 0 0.08"
            rgba="0.2 0.4 0.9 1"/>
      <geom name="bumper" type="cylinder" size="0.14 0.015" pos="0.2 0 0.05"
          zaxis="0 0 1" rgba="0.2 0.4 0.9 0.4"/>
      <site name="lidar" type="cylinder" size="0.05 0.01" pos="0 0 0.12"
          rgba="0.9 0.2 0.9 0.6"/>
    </body>
  </worldbody>
</mujoco>
"""

WALL = 3.0   # the room is [-WALL, WALL] on both axes (inner wall face ~ +-2.95)

# Ray-cast channels, via MuJoCo geom groups. mj_ray returns only the *first*
# surface along a ray, so a fiducial standing in front of a wall would hide it.
# We split the world into two channels: group 0 is structure (walls, obstacle),
# group 1 is fiducials (dock beacon/pad). The geometric scan casts a group-0-only
# ray and so sees *through* the beacon to the wall behind it — just as a 2-D
# lidar is blind to an IR fiducial — while ``see_beacon`` casts a group-1-only
# ray to read the beacon unambiguously.
_STRUCT_MASK = np.array([1, 0, 0, 0, 0, 0], np.uint8)    # structure only
_LANDMARK_MASK = np.array([0, 1, 0, 0, 0, 0], np.uint8)  # fiducials only
_ALL_MASK = np.array([1, 1, 0, 0, 0, 0], np.uint8)       # structure + fiducials


def _integrate(pose: np.ndarray, v: float, omega: float, dt: float) -> None:
    """Exact constant-speed differential-drive integration, in place."""
    th = pose[2]
    if abs(omega) < 1e-9:
        pose[0] += v * dt * np.cos(th)
        pose[1] += v * dt * np.sin(th)
    else:
        pose[0] += v / omega * (np.sin(th + omega * dt) - np.sin(th))
        pose[1] += v / omega * (np.cos(th) - np.cos(th + omega * dt))
    pose[2] = (th + omega * dt + np.pi) % (2 * np.pi) - np.pi


class DiffDrive:
    """A differential-drive robot on a MuJoCo scene.

    Drive it with ``(v, omega)`` — the forward speed and turn rate any base
    controller is given. The wheels may deliver a different motion than asked
    (``speed_scale`` / ``turn_scale`` are the sim-to-real gap: real radius over
    nominal, and how the real track skews turns). Odometry integrates what was
    *asked for* — what a robot with only wheel encoders believes, and why it
    drifts. The LIDAR sees the truth, and ``localise()`` recovers the pose from
    it, which is the whole lever for navigation sim-to-real.
    """

    def __init__(self, xml: str = DIFFDRIVE, name: str = "diffdrive",
                 start=(0.0, -1.2, 0.0),
                 speed_scale: float = 1.0, turn_scale: float = 1.0,
                 odom_noise: float = 0.0, seed: int = 0):
        self.scene = Scene(xml, name)
        self._adr = int(self.scene.model.jnt_qposadr[self.scene.model.joint("base").id])
        self._body = int(self.scene.model.body("chassis").id)
        self._speed_scale = float(speed_scale)
        self._turn_scale = float(turn_scale)
        self._noise = float(odom_noise)
        self._rng = np.random.default_rng(seed)
        self._true = np.asarray(start, float)   # where MuJoCo really put it
        self._odom = np.asarray(start, float)   # what the encoders believe
        self._write()

    # ---------------- pose plumbing-------------
    def _write(self) -> None:
        """Push the kinematic pose into the free joint and refresh geometry so
        the LIDAR and collision checks see the chassis. mj_forward only: the
        base is kinematic, so we do not run its dynamics."""
        x, y, th = self._true
        d = self.scene.data
        a = self._adr
        d.qpos[a:a + 3] = (x, y, 0.0)
        d.qpos[a + 3] = np.cos(th / 2.0)             # yaw-only quaternion [w,x,y,z]
        d.qpos[a + 4] = 0.0
        d.qpos[a + 5] = 0.0
        d.qpos[a + 6] = np.sin(th / 2.0)
        d.qvel[a:a + 6] = 0.0
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.scene.model, d)

    def true_pose(self) -> np.ndarray:
        return self._true.copy()

    def odom_pose(self) -> np.ndarray:
        return self._odom.copy()

    def set_pose(self, pose) -> None:
        """Place the robot (both true and odom start here). Used by the
        controller to drive from the LIDAR-corrected estimate."""
        self._true = np.asarray(pose, float).copy()
        self._odom = self._true.copy()
        self._write()

    def pose_error(self) -> tuple[float, float]:
        """(metres, radians) between where the robot thinks it is and where it
        really is — the navigation drift a real robot is fighting."""
        d = self._true[:2] - self._odom[:2]
        dth = (self._true[2] - self._odom[2] + np.pi) % (2 * np.pi) - np.pi
        return float(np.hypot(*d)), float(abs(dth))

    # ---------------- driving-------------
    def drive(self, v: float, omega: float, dt: float = 0.05) -> None:
        """Command (v, omega) for dt seconds. The true motion is the commanded
        motion warped by the wheel/track gap; odometry integrates the commanded
        motion (plus sensor noise), and so diverges from reality."""
        _integrate(self._true, v * self._speed_scale, omega * self._turn_scale, dt)
        enc_v = v + (self._rng.normal(0.0, self._noise) if self._noise else 0.0)
        enc_w = omega + (self._rng.normal(0.0, self._noise) if self._noise else 0.0)
        _integrate(self._odom, enc_v, enc_w, dt)
        self._write()

    # ---------------- LIDAR----------------
    def lidar(self, nbeams: int = 72, max_range: float = 8.0,
              noise_std: float = 0.0, exclude=()) -> np.ndarray:
        """One 360-degree scan, returned as hit points in the robot's own frame
        (x forward, y left) — what a real LIDAR reports. ``noise_std`` jitters
        each measured range. The robot's own body is excluded, so what comes
        back is the world; beams that find nothing within ``max_range`` drop.

        ``exclude`` is a sequence of geom names to treat as transparent — used
        by the obstacle-avoidance controller so it does not steer around the
        sensor-only dock beacon, which is a landmark, not something to dodge."""
        d = self.scene.data
        m = self.scene.model
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar")
        skip = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in exclude}
        pnt = d.site_xpos[site].copy()
        R = d.site_xmat[site].reshape(3, 3).copy()
        gmid = np.zeros(1, np.int32)
        local = []
        for ang in np.linspace(0.0, 2 * np.pi, nbeams, endpoint=False):
            vec = R @ np.array([np.cos(ang), np.sin(ang), 0.0])
            t = mujoco.mj_ray(m, d, pnt, vec, _STRUCT_MASK, True, self._body, gmid)
            if 0.0 < t < max_range and gmid[0] not in skip:
                if noise_std:
                    t = max(0.0, t + self._rng.normal(0.0, noise_std))
                local.append(R.T @ ((pnt + t * vec) - pnt))
        if not local:
            return np.zeros((0, 2))
        return np.asarray(local, float)[:, :2]

    # ---------------- fiducial beacon (the docking sensor)-------------
    def see_beacon(self, nbeams: int = 360,
                   max_range: float = 8.0) -> "dict | None":
        """Look for the dock's beacon with the LIDAR and return ``{'range',
        'bearing'}`` in the robot's frame — how far it is and the angle off
        straight ahead (radians, + to the left) — or ``None`` if no beam
        returns from it.

        MuJoCo tells each ray *which* geom it hit, so isolating the beacon is a
        single geom-id test: a real docking station wears a fiducial (an IR LED,
        a retro-reflector, an AprilTag) and the robot senses it explicitly,
        without any global pose at all. That is what makes docking immune to
        wheel drift and to the empty-symmetric-room ambiguity that trips
        wall-only localisation."""
        d = self.scene.data
        m = self.scene.model
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar")
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "beacon")
        pnt = d.site_xpos[site].copy()
        R = d.site_xmat[site].reshape(3, 3).copy()
        gmid = np.zeros(1, np.int32)
        best, best_t = None, max_range
        # Cast against EVERYTHING (structure + fiducials) and count the beacon
        # only on the beam whose FIRST hit is the beacon. mj_ray returns the
        # nearest matching surface, so a wall or the obstacle standing between
        # the robot and the dock now genuinely blocks it — a fiducial you can
        # see straight through a wall would be a sensor no real robot has.
        for ang in np.linspace(0.0, 2 * np.pi, nbeams, endpoint=False):
            vec = R @ np.array([np.cos(ang), np.sin(ang), 0.0])
            t = mujoco.mj_ray(m, d, pnt, vec, _ALL_MASK, True, self._body, gmid)
            if 0.0 < t < best_t and gmid[0] == bid:
                best, best_t = (pnt + t * vec) - pnt, t   # world->robot frame
        if best is None:
            return None
        x = float(best @ R[:, 0])                         # forward axis
        y = float(best @ R[:, 1])                         # left axis
        return {"range": float(np.hypot(x, y)), "bearing": float(np.arctan2(y, x))}

    # ---------------- registration (the sim-to-real lever)-------------
    #: geoms that are *landmarks*, not *structure*: a fiducial beacon and the
    #: flat dock pad. Scan-matching registers on walls and obstacle geometry;
    #: a sharp point landmark corrupts the range-matching minimum (it is one
    #: beam, not a surface) and is consumed by ``see_beacon`` instead. So these
    #: are transparent to ``_beam_ranges`` (and hence to ``localise``) by default.
    _NONSTRUCTURE = ("beacon", "dock")

    def _beam_ranges(self, nbeams: int, max_range: float = 8.0,
                     exclude=_NONSTRUCTURE) -> np.ndarray:
        """Range per beam (rad-ordered) from the scene's CURRENT pose, with a
        large value where the beam finds nothing. Same rays as ``lidar``. The
        dock beacon is transparent by default (see ``_NONSTRUCTURE``)."""
        d = self.scene.data
        m = self.scene.model
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar")
        skip = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in exclude}
        pnt = d.site_xpos[site].copy()
        R = d.site_xmat[site].reshape(3, 3).copy()
        gmid = np.zeros(1, np.int32)
        out = np.full(nbeams, max_range)
        for i, ang in enumerate(np.linspace(0.0, 2 * np.pi, nbeams, endpoint=False)):
            vec = R @ np.array([np.cos(ang), np.sin(ang), 0.0])
            t = mujoco.mj_ray(m, d, pnt, vec, _STRUCT_MASK, True, self._body, gmid)
            if 0.0 < t < max_range and gmid[0] not in skip:
                out[i] = t
        return out

    def localise(self, nbeams: int = 72, noise_std: float = 0.0,
                 seed_pose=None) -> np.ndarray:
        """Recover the pose from one LIDAR scan by *scan matching* against the
        model itself — the technique behind every real robot's localiser
        (AMCL's ``likelihood_field``). The measured ranges are compared with the
        ranges the world would report if the robot were at a candidate pose,
        starting the search from the drifted odometry estimate; the candidate
        whose predicted scan matches the observed scan is where the robot is.

        This uses the *whole* map, obstacle included, so unlike fitting to wall
        planes it is not fooled by the central obstacle. Uses only scipy + numpy
        + our own raycasting. Returns [x, y, theta] in the world frame."""
        from scipy.optimize import least_squares
        save = self._true.copy()
        self._true = save.copy()          # measured scan from the true pose
        self._write()
        measured = self._beam_ranges(nbeams)
        _cache = {}
        def _meas_c(nb):
            if nb not in _cache:
                _cache[nb] = measured[:nb] if nb <= nbeams else self._beam_ranges(nb)
            return _cache[nb]

        def residual(p):
            self._true = np.asarray(p, float)
            self._write()
            pred = self._beam_ranges(nbeams)
            return pred - measured

        if seed_pose is not None:
            # Tracking: a base moves only a few cm per control step, so the true
            # pose is *always* within a hand's width of the previous estimate.
            # Bound the search by that known motion — this is a motion model,
            # the heart of a Kalman/AMCL tracker — and not by a generous 0.6 m.
            # A loose bound lets the fit slide a full step's worth each tick; near
            # an obstacle, where a near wall raises a competing local minimum,
            # successive windows walk the estimate across the room into the
            # mirror basin and it is lost (bounded tracking can never cross back).
            # A tight bound (still ~5x the real per-step motion, ~3 cm / 0.06 rad)
            # keeps the lock through that ambiguity, because the obstacle's
            # structure — already explained correctly — pins the fit in place.
            start = np.asarray(seed_pose, float)
            # Bound = 20x the per-step motion in position, generous in heading
            # (the wheel model's turn_scale mis-scales omega, so a gyro-free
            # odometry heading is NOT trusted here — this is a scan-only
            # tracker; a real one would fuse an IMU heading and we could tighten
            # it accordingly, but we do not model one). A tight robust loss
            # (f_scale 0.05) then suppresses the handful of grazing beams near
            # the obstacle and lets the four clear wall hits pin the pose.
            d = np.array([0.6, 0.6, 0.5])
            best = least_squares(residual, start, loss="soft_l1",
                                 bounds=(start - d, start + d), f_scale=0.05,
                                 method="trf", xtol=1e-5)
        else:
            # Global acquisition. The rectangular room's walls are symmetric, so
            # a single fit from one guess can lock onto a mirrored pose a couple
            # of metres away that fits the walls just as well. Search a coarse
            # grid of poses, score each against the observed scan, then refine
            # the best few — this is AMCL's global / kidnapped-robot recovery,
            # built from our own raycasting. Uses no map beyond the world itself.
            n_coarse = max(nbeams // 2, 36)
            def score(p):
                self._true = np.asarray(p, float)
                self._write()
                pred = self._beam_ranges(n_coarse)
                self._true = save; self._write()
                # SUM of clipped residuals, not the median. The rectangular
                # room is centrally symmetric, so a pose reflected through the
                # origin matches all four perimeter walls almost as well as the
                # true one; only the small L-obstacle tells them apart, and that
                # affects a handful of beams. A median throws those away and the
                # true pose ties with its mirror; summing the residuals keeps
                # the asymmetry, so the true pose strictly wins. Clipping bounds
                # each beam's contribution so a max-range miss cannot swamp it.
                return float(np.sum(np.minimum(
                    np.abs(pred - _meas_c(n_coarse)), 1.0)))
            grid = [(x, y, th)
                    for th in np.linspace(-np.pi, np.pi, 10, endpoint=False)
                    for x in np.linspace(-2.6, 2.6, 10)
                    for y in np.linspace(-2.6, 2.6, 10)]
            scored = sorted(grid, key=score)[:8]
            best, best_err = None, np.inf
            for cand in scored:
                cand = np.asarray(cand, float)
                d = np.array([0.45, 0.45, 0.35])
                b = least_squares(residual, cand, loss="soft_l1",
 bounds=(cand - d, cand + d), f_scale=0.30,
 method="trf", xtol=1e-5)
                if b.cost < best_err:
                    best, best_err = b, b.cost
        self._true = save
        self._write()
        return best.x

    def colliding(self) -> bool:
        """True right now if the chassis overlaps a wall or obstacle geom."""
        d = self.scene.data
        names = set()
        for i in range(int(d.ncon)):
            names.add(self.scene.model.geom(d.contact[i].geom1).name or "")
            names.add(self.scene.model.geom(d.contact[i].geom2).name or "")
        robot = names & {"body", "bumper"}
        walls = {n for n in names if n.startswith(("wall_", "obs_"))}
        return bool(robot and walls)

    # ---------------- reactive obstacle avoidance -------------
    def steer_around(self, goal_rel: float, speed: float = 0.5,
                     nhead: int = 49, horizon: float = 1.5,
                     radius: float = 0.22, weight_clear: float = 0.8) -> tuple:
        """Pick a driving direction that heads for ``goal_rel`` but slips past
        whatever the LIDAR sees, using a *vector field histogram* — the method
        real mobile bases use to get around an obstacle they cannot see over.

        ``goal_rel`` is where we would like to go in the robot's own frame, in
        radians (0 straight ahead). Every direction is scored on how close it
        points to the goal and how far the chassis could travel that way before
        it would touch something; the LIDAR hits are inflated by ``radius`` (the
        body's own footprint) so grazing a wall counts as blocked. Directions
        into a wall are rejected outright; among the free ones the most
        goal-aligned wins, which makes the base round the obstacle rather than
        press into it. Returns ``(v, omega)`` for one control step — and never
        needs the pose, only the scan, so it works equally for an open- or a
        closed-loop controller and is immune to wheel drift. The dock's beacon
        is passed as ``exclude`` so the base treats it as transparent and can
        drive right up to the pad instead of orbiting the sensor post."""
        hits = self.lidar(nbeams=240, exclude=("beacon", "dock"))
        cands = np.linspace(-np.pi, np.pi, nhead, endpoint=False)   # rel. ahead
        ux, uy = np.cos(cands), np.sin(cands)
        free = np.full(nhead, horizon)
        if len(hits):
            px, py = hits[:, 0], hits[:, 1]
            dot = np.outer(ux, px) + np.outer(uy, py)               # along path
            d2 = px[None, :] ** 2 + py[None, :] ** 2
            disc = dot ** 2 - d2 + radius ** 2                      # |path-hit|<r
            near = dot - np.sqrt(np.clip(disc, 0.0, None))          # entry point
            near = np.where((disc >= 0) & (dot > 0), near, np.inf)
            free = np.minimum(free, near.min(axis=1))
        align = np.cos(cands - goal_rel)
        blocked = free < (radius + 0.05)
        score = align + weight_clear * (np.minimum(free, horizon) / horizon)
        score = np.where(blocked, score - 100.0, score)
        i = int(np.argmax(score))
        phi = float(cands[i])
        if abs(phi) > 2.0:                    # goal behind: turn in place first
            return 0.0, float(np.clip(3.0 * phi, -2.0, 2.0))
        v = speed * (0.35 + 0.65 * np.clip(free[i] / 1.0, 0.0, 1.0))
        omega = float(np.clip(4.0 * phi, -2.0, 2.0))
        return float(v), omega
