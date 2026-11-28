"""Tests for examples/rover_map.py — the rover recording (one true pose, one
believed pose and an occupancy map per step) and the top-down map renderer. The
recording exercises the real patrol + dock from nav_dock_s2r; rendering is done
on a slice so the test stays fast while still running the whole PIL pipeline."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import numpy as np

import videokit
import rover_map
from rover_map import _record, render_nav, meta_nav

GRID = 120


class TestMetaNav(unittest.TestCase):
    def test_meta_nav_has_the_documented_keys(self):
        for k in ("title", "sub", "metric", "fmt", "lL", "lR", "foot", "tolL", "tolR"):
            self.assertIn(k, meta_nav)
        self.assertIn("position", meta_nav["metric"].lower())


class TestRecord(unittest.TestCase):
    def test_record_returns_pose_pose_map_per_step(self):
        rec = _record("closed")
        self.assertGreater(len(rec), 50)
        for tp, est, occ in rec[:5]:
            self.assertEqual(np.asarray(tp).shape, (2,))
            self.assertEqual(np.asarray(est).shape, (2,))
            self.assertEqual(occ.shape, (GRID, GRID))
            self.assertTrue(occ.dtype == bool)
            self.assertTrue(occ.any())          # it has marked some walls


class TestRender(unittest.TestCase):
    def test_render_writes_a_video_from_recordings(self):
        rec = _record("closed")
        sl = rec[::40][:20]                     # keep it quick
        with tempfile.TemporaryDirectory() as td:
            videokit.POST = Path(td)
            out = Path(td) / "vitest_nav.mp4"
            render_nav(sl, list(sl), out)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
