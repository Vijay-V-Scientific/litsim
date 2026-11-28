"""Tests for the entry point examples/make_robot_videos.py — that the split
still presents the same import surface (VID, the factories, run_side_by_side,
_record, render_nav, _target_stride) and that the stride maths is right, so
`python examples/make_robot_videos.py` still finds everything after the split."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import make_robot_videos as m


class TestSurface(unittest.TestCase):
    def test_reexports_still_present(self):
        for name in ("make_go2", "make_skydio", "make_g1", "run_side_by_side",
                     "_record", "render_nav", "_target_stride", "VID", "main"):
            self.assertTrue(hasattr(m, name), f"missing {name}")

    def test_target_stride_targets_about_nine_seconds(self):
        # steps = 30*30 = 900 -> at 30 fps, to fit ~9s we want stride ~ steps/270
        self.assertEqual(m._target_stride({"steps": 900}, seconds=9.0),
                         max(1, int(900 / (9.0 * m.FPS))))
        # never below 1, even for absurdly short clips
        self.assertGreaterEqual(m._target_stride({"steps": 1}, seconds=9.0), 1)


if __name__ == "__main__":
    unittest.main()
