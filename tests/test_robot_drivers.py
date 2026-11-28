"""Tests for examples/robot_drivers.py — the thin re-exporter. Its whole job is
keeping `import robot_drivers` working after the per-robot drivers moved into
their own modules, so the test just checks the three names are present and are
the very functions from those modules (not copies)."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import robot_drivers
from drivers_go2 import make_go2
from drivers_skydio import make_skydio
from drivers_g1 import make_g1


class TestReexport(unittest.TestCase):
    def test_robot_drivers_reexports_the_three(self):
        self.assertIs(robot_drivers.make_go2, make_go2)
        self.assertIs(robot_drivers.make_skydio, make_skydio)
        self.assertIs(robot_drivers.make_g1, make_g1)

    def test_all_exports_resolve(self):
        self.assertEqual(set(robot_drivers.__all__),
                         {"make_go2", "make_skydio", "make_g1"})
        for name in robot_drivers.__all__:
            self.assertTrue(callable(getattr(robot_drivers, name)))


if __name__ == "__main__":
    unittest.main()
