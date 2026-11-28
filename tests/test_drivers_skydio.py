"""Tests for examples/drivers_skydio.py — the Skydio X2 quadrotor hover driver.
Checks the contract and that both a side runs: burn the open-loop rotor command
and the closed-loop pilot for a while and read the hover-point error (cm) with
no exception and a finite value."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import math, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import drivers_skydio
from drivers_skydio import make_skydio


def run_a_bit(side, ticks):
    for _ in range(ticks):
        side.tick()
    e = side.err()
    side.close()
    return e


class TestSkydioDriver(unittest.TestCase):
    def test_module_exports_the_factory(self):
        self.assertTrue(callable(make_skydio))

    def test_contract(self):
        meta, mo, mc, stride = make_skydio()
        for k in ("steps", "title", "sub", "metric", "fmt", "lL", "lR", "foot",
                  "tolL", "tolR"):
            self.assertIn(k, meta)
        self.assertIn("hover", meta["metric"].lower())
        self.assertTrue(meta["fmt"](12.3).endswith("cm"))
        self.assertGreater(meta["steps"], 0)
        self.assertGreaterEqual(stride, 1)

    def test_open_side_steps_and_reports_finite_hover_error(self):
        meta, mo, mc, stride = make_skydio()
        e = run_a_bit(mo(), 100)
        self.assertTrue(math.isfinite(e) and e >= 0.0)

    def test_closed_side_holds_nearer_than_open_after_gust(self):
        meta, mo, mc, stride = make_skydio()
        # run well past the gust at t=2.5s; the closed-loop pilot must stay
        # closer to station than the burnt open-loop command.
        eO = run_a_bit(mo(), 100)
        eC = run_a_bit(mc(), 100)
        self.assertLess(eC, eO)


if __name__ == "__main__":
    unittest.main()
