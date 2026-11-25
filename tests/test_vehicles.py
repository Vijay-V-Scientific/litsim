"""Tests for the mobile base: wheel gap, LIDAR geometry, scan-match localise,
the dock beacon, and the core mapping claim that a LIDAR-corrected map is
sharper than a dead-reckoned one. Headless; no hardware."""
import numpy as np
import pytest

from litsim.vehicles import DiffDrive, WALL


def test_drive_advances_and_odo_drifts():
    # wheels that under-roll by 15%: commanded 0.5 m/s for 2 s moves ~1.7 m
    # of *commanded* odometry but ~1.5 m of true motion
    r = DiffDrive(name="nav", speed_scale=0.85, turn_scale=1.0, seed=1)
    for _ in range(40):
        r.drive(0.5, 0.0, 0.05)
    _, oy = r.odom_pose()[:2]
    _, ty = r.true_pose()[0], r.true_pose()[1]
    assert np.hypot(*r.true_pose()[:2]) < np.hypot(*r.odom_pose()[:2])
    assert r.pose_error()[0] > 0.05      # odometry over-reports travel


def test_lidar_sees_the_walls():
    # centred, the enclosing walls are the farthest thing in every direction,
    # so no returned hit is further than the wall line
    r = DiffDrive(name="nav", seed=2)
    r.set_pose([0.0, 0.0, 0.0])
    pts = r.lidar(nbeams=72, max_range=8.0)
    assert pts.shape[1] == 2
    assert len(pts) == 72                     # enclosed: every beam returns
    dist = np.hypot(pts[:, 0], pts[:, 1])
    # structure lies inside the room; the farthest thing a centred scan can see
    # is a wall corner, at hypot(WALL, WALL)
    assert dist.max() <= np.hypot(WALL, WALL) + 1e-6
    # the wall straight ahead (the +x beam is index 0 of the linspace) is at ~WALL
    assert abs(dist[0] - WALL) < 0.05


def test_localise_recovers_drifted_odometry():
    # drive far enough for odometry to be visibly wrong, then let the LIDAR
    # correct it with bounded tracking (the controller's real path: seed from
    # the last estimate). A cold global acquire is deliberately NOT tested here
    # because an empty rectangular room is mirror-symmetric and a blind fit can
    # lock on the reflected pose — that degeneracy is why docking uses a beacon.
    r = DiffDrive(name="nav", speed_scale=1.2, turn_scale=1.1,
                  odom_noise=0.02, seed=3)
    tracked = r.odom_pose()
    for _ in range(60):
        r.drive(0.5, 0.4, 0.05)
        tracked = r.localise(seed_pose=tracked)
    true = r.true_pose()
    assert np.hypot(*np.subtract(r.odom_pose()[:2], true[:2])) > 0.2
    assert np.hypot(*np.subtract(tracked[:2], true[:2])) < 0.1


def test_beacon_range_and_bearing():
    r = DiffDrive(name="nav", seed=4)
    # at (0,-1.2) facing +x, the beacon at the origin is 1.2 m off the left arm:
    # range ~1.2, bearing +90 degrees (radians, +left)
    r.set_pose([0.0, -1.2, 0.0])
    b = r.see_beacon()
    assert b is not None
    assert abs(b["range"] - 1.2) < 0.06
    assert abs(b["bearing"] - np.pi / 2) < np.deg2rad(3)
    # tucked beyond the L-obstacle's corner, the beacon is occluded (verified)
    r.set_pose([1.5, 1.5, 2.0])
    assert r.see_beacon() is None


def test_localised_map_is_sharper_than_odometry():
    # the SLAM claim, in miniature: a short random walk, map stamped two ways
    from examples.nav_dock_s2r import build_map, PATROL
    kw = dict(speed_scale=1.1, turn_scale=0.9, odom_noise=0.01)
    o_o, smear_o = build_map(DiffDrive(name="n", seed=5, **kw), PATROL, False)
    o_l, smear_l = build_map(DiffDrive(name="n", seed=5, **kw), PATROL, True)
    assert smear_l < smear_o             # LIDAR-corrected is more accurate
    assert o_l.sum() > 0                  # and it still fills free space
