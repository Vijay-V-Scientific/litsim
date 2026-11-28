"""Tests for examples/drivers_g1.py — the Unitree G1 humanoid stance driver.
Checks the contract and that both stances run: the naive joint servo and the
gravity feedforward, reading the base-drop error (mm). Over enough steps the
feedforward stance keeps its base far closer to nominal than the naive servo,
which topples — that is the sim-to-real result the video sells."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import math, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import drivers_g1
from drivers_g1 import make_g1


def run_a_bit(side, ticks):
    for _ in range(ticks):
        side.tick()
    e = side.err()
    side.close()
    return e


class TestG1Driver(unittest.TestCase):
    def test_module_exports_the_factory(self):
        self.assertTrue(callable(make_g1))

    def test_contract(self):
        meta, mo, mc, stride = make_g1()
        for k in ("steps", "title", "sub", "metric", "fmt", "lL", "lR", "foot",
                  "tolL", "tolR"):
            self.assertIn(k, meta)
        self.assertIn("drop", meta["metric"].lower())
        self.assertTrue(meta["fmt"](3.4).endswith("mm"))
        self.assertGreater(meta["steps"], 0)
        self.assertGreaterEqual(stride, 1)

    def test_naive_side_steps_and_reports_finite_drop(self):
        meta, mo, mc, stride = make_g1()
        e = run_a_bit(mo(), 100)
        self.assertTrue(math.isfinite(e) and e >= 0.0)

    def test_feedforward_holds_base_far_better_than_naive(self):
        meta, mo, mc, stride = make_g1()
        eNaive = run_a_bit(mo(), 400)      # naive PD topples
        eFF = run_a_bit(mc(), 400)         # gravity feedforward stands
        self.assertLess(eFF, eNaive)


if __name__ == "__main__":
    unittest.main()
