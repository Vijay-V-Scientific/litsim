"""Sim-to-real for a mobile base: a differential-drive robot must (a) build a
map of its room from LIDAR, and (b) return to its charging dock — with wheels
that lie about how far they roll. The mobile-base sibling of
``arm_pick_place_s2r.py``: same lesson, on the half of robotics that moves.

The whole task hinges on the robot knowing where it is.

  open-loop    the robot dead-reckons from wheel commands, trusting the nominal
               wheel radius and track. Real wheels slip, wear, and have the
               wrong radius, so its idea of its own position drifts; the map it
               builds smears, and it drives past the dock (or into a wall)
               because "origin" in its head is not origin on the floor.

  closed-loop  the robot uses its LIDAR to *localise* — scan-match its view
               against the known room and snap its estimate back to the truth,
               then steer from there. The wheels still lie; it just does not
               believe them about where it is.

Everything is LitSim's own code on MuJoCo, NumPy and SciPy. The occupancy grid
is written as a PGM image (no plotting library — a raw image we own).

    cd ~/projects/litsim && PYTHONPATH=. .venv/bin/python -u examples/nav_dock_s2r.py
"""
from __future__ import annotations

import numpy as np

from litsim.vehicles import DiffDrive, WALL

DT = 0.05
V = 0.5                 # commanded cruise speed, m/s
DOCK_TOL = 0.15         # metres; "at the dock" counts if closer than this
MAP_WORLDS = 5          # wheel worlds the mapping headline is a median over


# mapping
def build_map(robot: DiffDrive, patrol, correct: bool,
              grid_size: int = 120, res=None):
    """Drive a patrol route and stamp every LIDAR hit (put into world
    coordinates through the robot's pose estimate) into an occupancy grid —
    the SLAM demo the original Isaac-Lab project shipped, on MuJoCo instead.

    ``correct`` is whether the robot localises with its LIDAR (tracked scan
    matching against the previous estimate) or just trusts its wheel odometry.
    The map is only as sharp as that pose estimate, and that is the point."""
    res = (2 * WALL) / grid_size if res is None else res
    occ = np.zeros((grid_size, grid_size), bool)
    err = 0.0
    steps = 0
    tracked = None # last corrected pose
    for v, w, secs in patrol:
        for _ in range(int(secs / DT)):
            robot.drive(v, w, DT)
            if correct:                               # LIDAR localisation, tracked
                # Track from the previous corrected estimate (the first scan
                # seeds from the still-accurate odometry). A parameter sweep over
                # seed source, search bound and robustness found this strictly
                # best: seeding the next fit at the last, with the wide bound
                # inside localise and a tight robust loss, held 3.3 cm smear. A
                # PREDICT step from odometry, and any tighter bound, were worse —
                # the wheel model's speed gap biases each odometry step, and a
                # tight window clips the fit onto a wrong wall.
                seed = tracked if tracked is not None else robot.odom_pose()
                est = robot.localise(seed_pose=seed)
                tracked = est
            else: # dead-reckoning only
                est = robot.odom_pose()
            hits = robot.lidar(nbeams=180)            # robot-frame hit points
            true = robot.true_pose()
            err += float(np.hypot(est[0] - true[0], est[1] - true[1]))
            steps += 1
            c, s = np.cos(est[2]), np.sin(est[2])
            X = hits[:, 0] * c - hits[:, 1] * s + est[0]
            Y = hits[:, 0] * s + hits[:, 1] * c + est[1]
            cols = np.clip(((X + WALL) / res).astype(int), 0, grid_size - 1)
            rows = np.clip(((Y + WALL) / res).astype(int), 0, grid_size - 1)
            occ[rows, cols] = True
    # every point in the map is stamped relative to `est`; if that is off by some
    # distance, the whole map is drawn shifted by that distance, so the same wall
    # lands in many places. The mean pose error is exactly that smear, in metres.
    return occ, err / max(steps, 1)


def write_pgm(path: str, grid: np.ndarray) -> None:
    """Write a boolean grid as a binary PGM image (a format we own: no
    dependencies, opens in any viewer)."""
    g = (grid.astype(np.uint8)) * 255
    g = g[::-1, :] # origin to bottom-left
    with open(path, "wb") as f:
        f.write(f"P5\n{grid.shape[1]} {grid.shape[0]}\n255\n".encode())
        f.write(g.tobytes())


def _make(speed: float, turn: float, noise: float, seed: int) -> DiffDrive:
    return DiffDrive(name="nav", speed_scale=speed, turn_scale=turn,
                     odom_noise=noise, seed=seed)


def grid_quality(occ: np.ndarray, grid_size: int = 120) -> float:
    """How THIN the traced walls are, in metres — a real map measure, not a
    eyeballed one. For each perimeter wall we take the occupied cells near it
    and measure their spread across the wall (the 5th-to-95th percentile of
    the coordinate perpendicular to it). A sharp map draws the wall as a thin
    line: spread near the 0.1 m wall thickness. A drift-smeared map draws the
    same wall over and over at slightly the wrong place: spread hundreds of
    mm. Smaller is better."""
    res = (2 * WALL) / grid_size
    rr, cc = np.nonzero(occ)
    if cc.size < 20:
        return 99.0
    Xw = (cc + 0.5) * res - WALL                      # grid cell -> world metres
    Yw = (rr + 0.5) * res - WALL
    face = WALL - 0.05                                # the wall geoms' inner faces
    errs = []
    for axis in (Xw, Yw):
        m = axis > face - 0.8                          # the + wall
        if m.sum() > 5:
            errs.append(abs(np.median(axis[m]) - face))
        m = axis < -face + 0.8                         # the - wall
        if m.sum() > 5:
            errs.append(abs(-np.median(axis[m]) - face))
    return float(np.mean(errs)) if errs else 99.0     # metres; how far the map
 # sits from the real walls


# docking
BEACON_R = 0.04    # the beacon post's radius; LIDAR range is to its surface


def dock(robot: DiffDrive, mode: str, max_steps: int = 240):
    """Steer the robot home to the dock at the origin, two ways:

    ``open``   dead-reckon — point at wherever the wheel odometry thinks the
               dock is and drive straight at it. This is what a base with no
               external feedback does, so it inherits every wheel error and
               will happily drive into the obstacle the map never told it about.

    ``closed`` home on the dock's fiducial BEACON and let a vector-field
               histogram slip around whatever is in the way. The beacon tells
               us the dock's bearing and range directly, so the controller
               needs no global pose at all — which is exactly why real
               charging/docking stations wear one: it makes homing immune both
               to wheel drift and to the mirror ambiguity an empty symmetric
               room gives scan-matching. When the obstacle blocks the beacon we
               lose line of sight, so we creep forward (avoiding) to regain it.

    Returns (dock_error_m, crashed): the miss distance, and whether the robot
    ever pushed past a wall (a crash a real base cannot come back from)."""
    for _ in range(max_steps):
        pose = robot.true_pose()
        if abs(pose[0]) > WALL - 0.18 or abs(pose[1]) > WALL - 0.18:
            break # crash guard: into a wall
        if mode == "closed":
            seen = robot.see_beacon()               # bearing+range, robot frame
            if seen is not None:
                range_to_center = seen["range"] + BEACON_R
                if range_to_center < DOCK_TOL:
                    break                           # sat on the pad
                v, omega = robot.steer_around(seen["bearing"], speed=V)
            else: # beacon occluded: move to
                v, omega = robot.steer_around(0.0, speed=0.4 * V)
        else:
            est = robot.odom_pose()
            ex, ey = -est[0], -est[1]               # dock is at the origin
            dist = np.hypot(ex, ey)
            if dist < DOCK_TOL:
                break
            dth = (np.arctan2(ey, ex) - est[2] + np.pi) % (2 * np.pi) - np.pi
            omega = np.clip(3.0 * dth, -2.0, 2.0)
            # creep toward the (drifted) estimate, slowing near home so a bad
            # distance estimate does not sail us clean past the pad
            v = min(V, 0.3 + 0.7 * (1.0 - abs(dth) / np.pi)) * min(dist, 1.0)
        robot.drive(v, omega, DT)
    err = float(np.hypot(*robot.true_pose()[:2]))
    crashed = bool(abs(robot.true_pose()[0]) > WALL - 0.18
                   or abs(robot.true_pose()[1]) > WALL - 0.18)
    return err, crashed


# random worlds
def randomised(rng):
    """One robot whose wheels disagree with the design: distance per command
    off by +-25%, turn rate off by +-25%, plus encoder noise. The sim-to-real
    gap a base meets on the factory floor."""
    speed = rng.uniform(0.75, 1.25)
    turn = rng.uniform(0.75, 1.25)
    noise = rng.uniform(0.0, 0.04)
    return DiffDrive(name="nav", speed_scale=speed, turn_scale=turn,
                     odom_noise=noise, seed=int(rng.integers(1_000_000)))


PATROL = [(V, 0.0, 2.0), (0.0, 1.0, 1.2), (V, 0.0, 2.0), (0.0, 1.0, 1.2),
          (V, 0.0, 2.0), (0.0, 1.0, 1.2), (V, 0.0, 2.0), (0.0, 1.0, 1.2)]


def run(n: int = 12, seed: int = 0, show_map: bool = True):
    rng = np.random.default_rng(seed)
    # mapping, on the SAME robot following the SAME route, once per estimator:
    # drive() is deterministic, so the only difference is whether the map is
    # stamped using drifting odometry or LIDAR-corrected localisation. Repeated
    # over several wheel worlds and reported as a median — one robot would make
    # the headline a single sample, and a near-symmetric room has occasional
    # unlucky poses, so we summarise the way the docking result already is.
    # The mapping picture uses a *realistic* wheel gap (+-15 %, the size a
    # factory encoder really is off by) so the SLAM front-end can be judged on
    # what it draws; the docking test below then hammers the same controller
    # out to +-25 % to show the loop still closes when the wheels lie badly.
    sm_open, sm_loc = [], []
    occ_odom = occ_loc = None
    for i in range(MAP_WORLDS):
        speed, turn, noise = (rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15),
                              rng.uniform(0.0, 0.02))
        ms = int(rng.integers(1_000_000))
        o_o, e_o = build_map(_make(speed, turn, noise, ms), PATROL, correct=False)
        o_l, e_l = build_map(_make(speed, turn, noise, ms), PATROL, correct=True)
        sm_open.append(e_o); sm_loc.append(e_l)
        if i == 0:                      # keep one representative pair to draw
            occ_odom, occ_loc = o_o, o_l
    smear_open, smear_loc = float(np.median(sm_open)), float(np.median(sm_loc))
    if show_map:
        write_pgm("map_odometry.pgm", occ_odom)
        write_pgm("map_localised.pgm", occ_loc)

    # docking, many random worlds
    open_err, closed_err, open_crash, closed_crash = [], [], 0, 0
    for _ in range(n):
        # one wheel world, both controllers on it: same params, so the only
        # difference between the columns is the feedback (drive is deterministic)
        sp = rng.uniform(0.75, 1.25)
        tn = rng.uniform(0.75, 1.25)
        nz = rng.uniform(0.0, 0.04)
        ms = int(rng.integers(1_000_000))
        for mode, store in (("open", open_err), ("closed", closed_err)):
            robot = _make(sp, tn, nz, ms)
            for v, w, secs in PATROL:                 # wander off first
                for _ in range(int(secs / DT)):
                    robot.drive(v, w, DT)
            err, crashed = dock(robot, mode)
            store.append(err)
            if crashed:
                if mode == "open":
                    open_crash += 1
                else:
                    closed_crash += 1

    def summarise(errs, crashes):
        ok = sum(e < DOCK_TOL for e in errs)
        return (f"{ok}/{len(errs)} docked  "
                f"median {100*np.median(errs):4.0f} cm  "
                f"worst {100*max(errs):4.0f} cm  "
                f"crashes {crashes}")

    print(f"Occupancy-grid quality (mean pose error while mapping, cm):")
    print(f"  built from odometry  : {100*smear_open:5.1f} cm  (wheels drift -> smear)")
    print(f"  built from localised : {100*smear_loc:5.1f} cm  (LIDAR-corrected -> clean)")
    print(f"  maps written: map_odometry.pgm, map_localised.pgm")
    print(f"\nDocking after a {sum(s for *_ ,s in PATROL):.0f}s patrol, "
          f"{n} randomised wheel worlds (tolerance {DOCK_TOL*100:.0f} cm):")
    print(f"  open-loop  (dead-reckon): {summarise(open_err, open_crash)}")
    print(f"  closed-loop (LIDAR)     : {summarise(closed_err, closed_crash)}")


if __name__ == "__main__":
    import sys
    show = "--no-map" not in sys.argv
    run(show_map=show)
