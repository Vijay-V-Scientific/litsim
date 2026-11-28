"""Tests for examples/scenelab.py — the camera builders and a real (tiny,
cartpole-sized) side-by-side render through run_side_by_side, so the shared
engine the 3D robot videos depend on is exercised without loading the heavy
Menagerie models. Uses the lightweight litsim robot library + a fake Side."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import mujoco

from litsim import robots
import videokit
from scenelab import fit_cam, sky_cam, Side, run_side_by_side


class TestCameras(unittest.TestCase):
    def test_fit_cam_returns_a_finite_free_camera(self):
        sc = robots.load("arm")
        cam = fit_cam(sc.model)
        self.assertIsInstance(cam, mujoco.MjvCamera)
        self.assertTrue(cam.distance > 0)
        self.assertTrue(all(abs(x) < 1e9 for x in cam.lookat))

    def test_fit_cam_track_switches_to_tracking_camera(self):
        sc = robots.load("arm")
        cam = fit_cam(sc.model, track="base")
        self.assertEqual(cam.type, mujoco.mjtCamera.mjCAMERA_TRACKING)

    def test_sky_cam_returns_a_camera_looking_at_the_hover(self):
        cam = sky_cam()
        self.assertTrue(cam.distance > 0)
        self.assertGreater(cam.lookat[2], 0.0)   # aim above the ground plane


class _FakeSide(Side):
    """A Side that just steps physics and reports a constant error, so the
    engine loop can be tested without a real controller."""
    def tick(self):
        for _ in range(2):
            mujoco.mj_step(self.scene.model, self.data)
    def err(self):
        return 1.0
    def close(self):
        pass


class TestSideBySideEngine(unittest.TestCase):
    def test_run_side_by_side_writes_a_real_video(self):
        with tempfile.TemporaryDirectory() as td:
            videokit.POST = Path(td)   # keep test posters out of the site assets
            sc = robots.load("cartpole")
            cam = fit_cam(sc.model)
            mk = lambda: _FakeSide(sc, cam)
            meta = dict(steps=12, title="T", sub="S", metric="err",
                        fmt=lambda e: f"{e:.1f}", lL="L", lR="R",
                        foot="{0}/{1}", tolL=5.0, tolR=5.0)
            out = Path(td) / "vitest_scenelab.mp4"
            run_side_by_side(meta, out, mk, mk, stride=2, final_beat=0.0)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
