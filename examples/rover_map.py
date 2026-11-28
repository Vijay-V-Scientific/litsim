"""LitSim demo — Rover mobile base, drawn as the map the robot builds.

The mobile-base sim-to-real gap (wheel odometry that lies about distance) is
invisible in a 3D view, so this video is the top-down occupancy map: a white
ring marks where the rover really is, an orange dot where it thinks it is. The
metric is that gap — localisation error. `open` builds the map trusting wheel
odometry (it smears and drifts off the ring); `closed` scan-matches with LIDAR
and keeps it sharp. Both run the real patrol + dock from nav_dock_s2r.py."""
from __future__ import annotations

import videokit # noqa: F401  sets MUJOCO_GL + sys.path
import numpy as np
from PIL import Image, ImageDraw

from videokit import Writer, hud, footer, CW, CH, GAP, HEADER, PW, PH, FPS, BGC


def _record(mode):
    """Run one patrol + dock, recording per-step true/estimated position and
    the occupancy map built so far. `open` localises with wheel odometry only,
    `closed` with LIDAR scan-matching. Mirrors examples/nav_dock_s2r.py."""
    from litsim.vehicles import DiffDrive, WALL
    import nav_dock_s2r as navex
    GRID, res = 120, (2 * WALL) / 120
    rng = np.random.default_rng(3)
    sp, tn, nz = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15), rng.uniform(0, 0.02)
    robot = DiffDrive(name="nav", speed_scale=sp, turn_scale=tn,
                      odom_noise=nz, seed=int(rng.integers(1_000_000)))
    occ = np.zeros((GRID, GRID), bool)
    tracked = None
    rec = []

    def stamp(est):
        nonlocal occ
        hits = robot.lidar(nbeams=180)
        c, s = np.cos(est[2]), np.sin(est[2])
        X = hits[:, 0] * c - hits[:, 1] * s + est[0]
        Y = hits[:, 0] * s + hits[:, 1] * c + est[1]
        cols = np.clip(((X + WALL) / res).astype(int), 0, GRID - 1)
        rows = np.clip(((Y + WALL) / res).astype(int), 0, GRID - 1)
        occ[rows, cols] = True

    for v, w, secs in navex.PATROL:
        for _ in range(int(secs / navex.DT)):
            robot.drive(v, w, navex.DT)
            est = robot.odom_pose()
            if mode == "closed":
                seed = tracked if tracked is not None else est
                est = robot.localise(seed_pose=seed)
                tracked = est
            stamp(est)
            rec.append((robot.true_pose()[:2].copy(), est[:2].copy(), occ.copy()))
    # then dock, steering by odometry (open) or the fiducial beacon (closed)
    for _ in range(240):
        tp = robot.true_pose()
        if abs(tp[0]) > WALL - 0.18 or abs(tp[1]) > WALL - 0.18:
            break
        if mode == "closed":
            seen = robot.see_beacon()
            if seen is not None:
                rc = seen["range"] + navex.BEACON_R
                if rc < navex.DOCK_TOL:
                    v, w = 0.0, 0.0
                    robot.drive(v, w, navex.DT); break
                v, w = robot.steer_around(seen["bearing"], speed=navex.V)
            else:
                v, w = robot.steer_around(0.0, speed=0.4 * navex.V)
            est = robot.localise(seed_pose=tracked)
            tracked = est
        else:
            est = robot.odom_pose()
            ex, ey = -est[0], -est[1]
            dist = np.hypot(ex, ey)
            if dist < navex.DOCK_TOL:
                break
            dth = (np.arctan2(ey, ex) - est[2] + np.pi) % (2 * np.pi) - np.pi
            w = np.clip(3.0 * dth, -2.0, 2.0)
            v = min(navex.V, 0.3 + 0.7 * (1 - abs(dth) / np.pi)) * min(dist, 1.0)
        robot.drive(v, w, navex.DT)
        rec.append((robot.true_pose()[:2].copy(), est[:2].copy(), occ.copy()))
    return rec


meta_nav = dict(
    title="LitSim sim-to-real — Rover mobile base, two localisers",
    sub="wheels lie about distance  ·  white ring = true, orange = where it thinks it is",
    metric="position error", fmt=lambda e: f"{e:5.1f} cm",
    lL="OPEN-LOOP  ·  trusts wheel odometry",
    lR="LITSIM CLOSED-LOOP  ·  LIDAR localisation",
    foot="Same lying wheels: odometry drifts {0}, LIDAR-localised tracks to {1}.",
    tolL=10.0, tolR=10.0)   # 10 cm = "knows where it is"


def render_nav(recL, recR, out):
    from litsim.vehicles import WALL
    S = 700.0 / (2 * WALL)
    w = Writer(out)
    canvas = Image.new("RGB", (CW, CH), BGC)
    dr = ImageDraw.Draw(canvas)
    n = min(len(recL), len(recR))
    stride = max(1, n // (10 * FPS))
    for k in range(0, n, stride):
        for (rec, x0) in ((recL, GAP), (recR, GAP + PW + GAP)):
            tp, est, occ = rec[k]
            occ_arr = np.ascontiguousarray(np.flipud((occ * 255).astype(np.uint8)))
            occ_img = Image.fromarray(occ_arr).resize((PH, PH))
            tile = Image.new("RGB", (PH, PH), (16, 20, 32))
            tile.paste(Image.composite(occ_img.convert("RGB"), tile,
                Image.new("L", occ_img.size, 90)), (0, 0))
            d = ImageDraw.Draw(tile)
            d.rectangle([int(0.05*S), int(0.05*S), int(PH-0.05*S), int(PH-0.05*S)],
 outline=(120, 60, 60), width=3)          # walls
            def P(p): return (x0 + int(WALL*S) + int(p[0]*S),
                              HEADER + PH - int(WALL*S) - int(p[1]*S))
            d.rectangle([P((0,0))[0]-8, P((0,0))[1]-8, P((0,0))[0]+8, P((0,0))[1]+8],
 fill=(70, 220, 200))                     # the dock pad
            d.ellipse([P(est)[0]-6, P(est)[1]-6, P(est)[0]+6, P(est)[1]+6],
 fill=(255, 150, 70))                      # where it THINKS it is
            d.ellipse([P(tp)[0]-7, P(tp)[1]-7, P(tp)[0]+7, P(tp)[1]+7],
 outline=(255, 255, 255), width=2)        # where it really is
            canvas.paste(tile, (x0, HEADER))
        L_ = recL[min(k, len(recL) - 1)]
        R_ = recR[min(k, len(recR) - 1)]
        locL = float(np.hypot(*(L_[1] - L_[0]))) * 100   # odometry/localised vs true
        locR = float(np.hypot(*(R_[1] - R_[0]))) * 100
        hud(dr, meta_nav, locL, locR,
            locL <= meta_nav["tolL"], locR <= meta_nav["tolR"])
        footer(dr, meta_nav, locL, locR)
        w.emit(canvas)
    for _ in range(int(1.0 * FPS)):
        w.emit(canvas)
    w.close()
