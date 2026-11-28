"""Tests for litsim/video.py — the display layer that brightens a physics-only
MJCF for the camera, the auto-framing, and a real short headless render. The
render exercises the full ffmpeg/EGL path so a broken video pipeline fails here
rather than at demo time."""
import os
import tempfile
import unittest

import numpy as np

from litsim import robots, video


class TestLighting(unittest.TestCase):
    def test_add_lighting_injects_skybox_and_lit_floor(self):
        xml = ('<mujoco><worldbody>'
               '<geom name="floor" type="plane" size="1 1 1"/>'
               '</worldbody></mujoco>')
        out = video.add_lighting(xml)
        self.assertIn("lit_grid", out)
        self.assertIn('material="lit_floor"', out)

    def test_add_lighting_skips_models_already_ready(self):
        xml = "<mujoco><skybox/><worldbody></worldbody></mujoco>"
        self.assertEqual(video.add_lighting(xml), xml)

    def test_add_lighting_honours_grid_repeat(self):
        xml = '<mujoco><worldbody></worldbody></mujoco>'
        out = video.add_lighting(xml, grid_repeat=10)
        self.assertIn('texrepeat="10 10"', out)


class TestDisplay(unittest.TestCase):
    def test_apply_display_returns_the_same_model(self):
        sc = robots.load("cartpole")
        self.assertIs(video.apply_display(sc.model), sc.model)

    def test_apply_display_enables_the_headlight(self):
        sc = robots.load("cartpole")
        m = video.apply_display(sc.model)
        # headlight.active is an int flag in MuJoCo 4.0; we set it to 1.
        self.assertEqual(int(m.vis.headlight.active), 1)


class TestAutoframe(unittest.TestCase):
    def test_autoframe_returns_centre_and_positive_distance(self):
        sc = robots.load("arm")
        centre, distance = video.autoframe(sc.model, sc.data)
        self.assertEqual(np.asarray(centre).shape, (3,))
        self.assertGreater(distance, 0.0)

    def test_autoframe_pulls_back_for_a_physically_larger_robot(self):
        # The point of autoframe is that the camera distance tracks the robot's
        # physical size. Inflating every geom's size (same joints, bigger body)
        # must push the camera back. Deterministic, unlike comparing two robots.
        # autoframe sizes the shot from each geom's bounding radius
        # (model.geom_rbound), so inflating that must push the camera back.
        small = robots.load("arm")
        d_small = video.autoframe(small.model, small.data)[1]
        big = robots.load("arm")
        big.model.geom_rbound *= 5.0
        d_big = video.autoframe(big.model, big.data)[1]
        self.assertGreater(d_big, d_small)


class TestRecord(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MUJOCO_GL") == "egl",
                         "needs the headless EGL backend")
    def test_record_writes_a_nonempty_mp4(self):
        sc = robots.load("cartpole")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "tiny.mp4")
            info = video.record(sc, actions=lambda t: np.array([0.0]),
                                out=out, fps=10, width=160, height=120,
                                stride=2, max_frames=6, steps=40)
            self.assertEqual(info["frames"], 6)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 0)


if __name__ == "__main__":
    unittest.main()
