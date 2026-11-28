"""Tests for examples/drivers_go2.py — the Unitree Go2 crouch driver. Checks
the driver's contract (meta dict, two side-factories, stride) and that a side
built by the driver actually runs: step the bridge + controller and read the
height-error HUD value, open-loop and closed-loop, with no exceptions and a
finite number."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import math, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import drivers_go2
from drivers_go2 import make_go2


def run_a_bit(side, ticks):
    for _ in range(ticks):
        side.tick()
    e = side.err()
    side.close()
    return e


class TestGo2Driver(unittest.TestCase):
    def test_module_exports_the_factory(self):
        self.assertTrue(callable(make_go2))

    def test_contract(self):
        meta, mo, mc, stride = make_go2()
        for k in ("steps", "title", "sub", "metric", "fmt", "lL", "lR", "foot",
                  "tolL", "tolR"):
            self.assertIn(k, meta)
        self.assertIn("height", meta["metric"].lower())
        self.assertTrue(meta["fmt"](3.4).endswith("mm"))
        self.assertGreater(meta["steps"], 0)
        self.assertGreaterEqual(stride, 1)
        self.assertTrue(callable(mo) and callable(mc))

    def test_open_side_steps_and_reports_finite_height_error(self):
        meta, mo, mc, stride = make_go2()
        e = run_a_bit(mo(), 100)
        self.assertTrue(math.isfinite(e) and e >= 0.0)

    def test_closed_side_steps_and_reports_finite_height_error(self):
        meta, mo, mc, stride = make_go2()
        e = run_a_bit(mc(), 100)
        self.assertTrue(math.isfinite(e) and e >= 0.0)


if __name__ == "__main__":
    unittest.main()
