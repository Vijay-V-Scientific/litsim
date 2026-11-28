"""Tests for the per-robot demo drivers and their import surface. Each
make_*() must return (meta, open_factory, closed_factory, stride) with a
complete meta dict — the shared engine loop relies on every key. Loading a
Menagerie model and stepping it is exercised in test_scenelab; here we only
check the contract and the honest per-robot metric, so no video is rendered."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import robot_drivers
from drivers_go2 import make_go2
from drivers_skydio import make_skydio
from drivers_g1 import make_g1

META_KEYS = {"steps", "title", "sub", "metric", "fmt", "lL", "lR", "foot",
             "tolL", "tolR"}


def check_contract(case, driver):
    meta, mo, mc, stride = driver()
    case.assertIsInstance(meta, dict)
    for k in META_KEYS:
        case.assertIn(k, meta)
    case.assertTrue(callable(meta["fmt"]))
    case.assertGreater(meta["steps"], 0)
    case.assertIsInstance(stride, int)
    case.assertGreaterEqual(stride, 1)
    case.assertTrue(callable(mo) and callable(mc))
    case.assertEqual(meta["foot"].count("{0}"), 1)
    case.assertEqual(meta["foot"].count("{1}"), 1)


class TestGo2(unittest.TestCase):
    def test_contract(self):
        check_contract(self, make_go2)
    def test_height_is_the_labeled_metric(self):
        # the crouch is sub-pixel on a 40 cm dog; height is what the HUD shows
        self.assertIn("height", make_go2()[0]["metric"].lower())
        self.assertTrue(make_go2()[0]["fmt"](3.4).endswith("mm"))


class TestSkydio(unittest.TestCase):
    def test_contract(self):
        check_contract(self, make_skydio)
    def test_metric_is_hover_drift_in_centimetres(self):
        meta = make_skydio()[0]
        self.assertIn("hover", meta["metric"].lower())
        self.assertTrue(meta["fmt"](12.3).endswith("cm"))


class TestG1(unittest.TestCase):
    def test_contract(self):
        check_contract(self, make_g1)
    def test_metric_is_base_drop(self):
        self.assertIn("drop", make_g1()[0]["metric"].lower())


class TestReexport(unittest.TestCase):
    def test_robot_drivers_reexports_the_three(self):
        self.assertIs(robot_drivers.make_go2, make_go2)
        self.assertIs(robot_drivers.make_skydio, make_skydio)
        self.assertIs(robot_drivers.make_g1, make_g1)


if __name__ == "__main__":
    unittest.main()
