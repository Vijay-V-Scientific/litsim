"""Tests for the robot library litsim/robots.py — every MJCF string compiles,
the registry is complete, dimensions are what we advertise, and bad names fail
loudly. Compiling a model needs no GL context, so these run anywhere."""
import unittest

from litsim import robots
from litsim.core import Scene, ARM, CARTPOLE


class TestRobotLibrary(unittest.TestCase):
    def test_registry_has_the_four_shipped_robots(self):
        self.assertEqual(set(robots.LIBRARY),
                         {"cartpole", "arm", "quadrotor", "quadruped"})

    def test_library_xml_is_reexported_from_core(self):
        # `from litsim.robots import ARM` must be the same string, not a copy.
        self.assertIs(robots.ARM, ARM)
        self.assertIs(robots.CARTPOLE, CARTPOLE)

    def test_each_robot_compiles_to_a_scene(self):
        for name in robots.LIBRARY:
            with self.subTest(robot=name):
                sc = robots.load(name)
                self.assertIsInstance(sc, Scene)
                self.assertGreater(sc.model.nu, 0)     # has actuators
                self.assertGreater(sc.model.nq, 0)     # has generalized coords
                self.assertGreater(sc.model.nbody, 0)

    def test_actuator_dimensions_match_spec(self):
        # These numbers appear in the docs and videos; if the MJCF changes the
        # example controllers break, so pin them.
        dims = {"cartpole": 1, "arm": 3, "quadrotor": 4, "quadruped": 8}
        for name, nu in dims.items():
            with self.subTest(robot=name):
                self.assertEqual(robots.load(name).model.nu, nu)

    def test_free_flying_bodies_have_a_freejoint(self):
        # quadrotor / quadruped are not welded to the world: they have more
        # coordinates than actuators because of their free base joint.
        self.assertGreater(robots.load("quadrotor").model.nq,
                           robots.load("quadrotor").model.nu)

    def test_unknown_robot_raises_key_error(self):
        with self.assertRaises(KeyError) as ctx:
            robots.load("no-such-robot")
        self.assertIn("unknown robot", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
