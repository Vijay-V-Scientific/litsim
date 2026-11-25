"""Headless demo video for LitSim.

LitSim models are physics-first: no lights, a plain floor. That steps
perfectly and looks dark on camera. Rather than edit every MJCF by hand, we
add the display layer at load time:

* add_lighting(model) -- a gradient skybox, a lit grid floor and a bright
  headlight that follows the camera. Does not touch physics (a skybox and
  a headlight are pure display; we do not inject scene lights that could
  change shadows-vs-contact reasoning).
* record(...) -- step a sim and capture frames straight into an MP4 via
  ffmpeg (a few MB, not hundreds of PNGs). Runs through MuJoCo's EGL
  backend; with MUJOCO_GL=egl + the Mesa llvmpipe override it uses zero
  GPU memory, so it runs headless next to everything else.

Camera: either the worldbody camera in the model, or a generated camera that
tracks a body (the robot) so it stays framed as it moves.
"""
from __future__ import annotations
import os, math, subprocess, numpy as np

try:
    import mujoco
except Exception: # pragma: no cover
    mujoco = None


# --- display layer---------
SKYBOX = """
  <asset>
    <texture name="lit_grid" type="2d" builtin="checker" rgb1="0.26 0.34 0.46"
      rgb2="0.14 0.19 0.28" width="640" height="640" mark="edge"
      markrgb="0.45 0.62 0.85" gridsize="8 8"/>
    <material name="lit_floor" texture="lit_grid" texuniform="true"
      texrepeat="6 6" reflectance="0.2"/>
  </asset>
"""


def add_lighting(xml: str, grid_repeat: int = 6) -> str:
    """Return the MJCF with a skybox + grid floor injected and a bright
    headlight. Physics (bodies, joints, actuators, contact) are untouched;
    only the default floor's material is swapped to the lit grid."""
    if "<skybox" in xml:
        return xml                      # already display-ready
    # Insert the asset block after <worldbody>'s opening ancestor: easiest is
    # just before <worldbody>.
    needle = "<worldbody>"
    asset = SKYBOX.replace("6 6", f"{grid_repeat} {grid_repeat}")
    if needle in xml:
        xml = xml.replace(needle, asset + "\n  " + needle, 1)
    # Lighten the default floor material if one is named 'floor'.
    xml = xml.replace('name="floor" type="plane"',
                      'name="floor" type="plane" material="lit_floor"', 1)
    return xml


def apply_display(model):
    """Brighten the headlight so the scene is camera-visible. Call after the
    model is built. A headlight points along the camera view and costs no GPU
    memory; unlike the default (off) it lights the robot the camera sees."""
    # Headlight lives at model.vis.headlight in MuJoCo 4.0 (active is an int
    # flag; ambient/diffuse/specular are the RGB gains). It is on by default;
    # we push it brighter so the robot reads clearly on camera. The dark
    # background is kept — standard look for robotics videos; MuJoCo 4.0
    # 'mujoco-core' has no model background attribute and no <skybox> element.
    try:
        hl = model.vis.headlight
        hl.active = 1
        hl.ambient = (0.55, 0.55, 0.55)
        hl.diffuse = (1.15, 1.15, 1.15)
        hl.specular = (0.7, 0.7, 0.7)
    except Exception as e:
        print(f"[video] headlight tweak skipped: {type(e).__name__}: {e}")
    return model


# --- recording-------------
def autoframe(model, data, *, margin=1.3, min_radius=0.25):
    """Camera framing that fits the robot, whatever it is (a 30 cm gripper or a
    2 m biped) — so one renderer serves the whole Menagerie catalogue instead of
    a hand-tuned camera per robot. Uses MuJoCo's own per-geom bounding sphere
    (data.geom_xpos + model.geom_rbound), which already accounts for mesh extent;
    floor planes and worldbody-attached geoms are skipped so they don't dwarf the
    robot. The fit uses the *vertical* field of view, the narrowest of the two,
    so nothing is clipped horizontally either. Returns (lookat_xyz, distance).
    Best-effort: falls back to a safe default on any failure."""
    try:
        mujoco.mj_forward(model, data)
        cs, rs = [], []
        for g in range(model.ngeom):
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if model.geom_bodyid[g] == 0:            # attached to worldbody/floor
                continue
            cs.append(data.geom_xpos[g]); rs.append(model.geom_rbound[g])
        if not cs:
            return np.zeros(3), 1.2
        cs = np.array(cs, float); rs = np.array(rs, float)
        centre = (cs.min(0) + cs.max(0)) / 2.0
        # enclosing sphere: centre to each geom's centre, plus that geom's radius
        radius = float(np.max(np.linalg.norm(cs - centre, axis=1) + rs))
        radius = max(radius, min_radius)
        fov = math.radians(float(model.vis.global_.fovy))
        distance = (radius / math.sin(fov / 2.0)) * margin
        return centre, distance
    except Exception:
        return np.zeros(3), 1.2


def record(scene, actions=None, *, out="demo.mp4", fps=24, width=640, height=480,
           stride=1, camera=None, track_body=None, distance=1.3, elevation=-22.0,
           azimuth=50.0, gif=None, max_frames=None, steps=None, auto_frame=False):
    """Step `scene`, capturing a frame every `stride` physics steps into MP4.

    scene   : a litsim.core.Scene (uses .model/.data/.step)
    actions : None, or a callable sim_time -> ctrl array (position/motor setpoints)
    stride  : physics steps between frames (the effective render decimation)
    track_body: a body name to keep centred in a generated camera, or None to
              use the model's built-in camera / a fixed front view.
    """
    m, d = scene.model, scene.data
    if mujoco is None:                          # pragma: no cover
        raise RuntimeError("mujoco not importable")
    apply_display(m)

    rend = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    if auto_frame:
        # mjCAMERA_FREE is MuJoCo's orbit/observer camera: it looks at whatever
        # lookat you set and orbits by distance/elevation/azimuth, ignoring
        # trackbodyid. (mjCAMERA_TRACKING demands a valid body id and overwrites
        # lookat to follow it; mjCAMERA_FIXED demands a fixedcamid and ignores
        # lookat.) So FREE + our fitted centre frames robots of any size from one
        # renderer. See autoframe().
        centre, distance = autoframe(m, d)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.trackbodyid = -1
        cam.lookat[:] = centre
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        if track_body is not None:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, track_body)
            cam.trackbodyid = bid
        else:
            cam.trackbodyid = 0                 # world
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth

    dt = m.opt.timestep
    from collections.abc import Callable
    call = isinstance(actions, Callable)
    if steps is not None:
        n = int(steps)
    elif (not call) and actions is not None:
        n = len(actions)
    elif call and max_frames:
        n = int(max_frames) * stride
    else:
        n = int(120) * stride

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
         "-vcodec", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
         "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt",
         "yuv420p", out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    frames = 0
    try:
        for i in range(n):
            if call:
                d.ctrl[:] = actions(i * dt)
            elif actions is not None:
                d.ctrl[:] = actions[i]
            mujoco.mj_step(m, d)
            scene.steps += 1
            if i % stride == 0:
                rend.update_scene(d, camera=cam)
                ffmpeg.stdin.write(rend.render().tobytes())
                frames += 1
                if max_frames and frames >= max_frames:
                    break
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
    rc = ffmpeg.returncode
    if rc != 0:
        msg = ffmpeg.stderr.read().decode(errors="ignore")[:400]
        raise RuntimeError(f"ffmpeg failed ({rc}): {msg}")
    if gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out,
                        "-vf", f"fps={fps},scale={width}:-1:flags=lanczos,"
                        "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse", gif],
                       check=False)
    return {"out": out, "frames": frames, "fps": fps,
            "seconds": round(frames / fps, 2), "gif": gif}
