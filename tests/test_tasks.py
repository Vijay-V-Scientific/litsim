"""Tests for litsim/tasks.py — the gym-style task API, the success/termination
logic, and the shipped controllers. Kept small and deterministic so they run
headless in well under a second."""
import unittest

import numpy as np

from litsim import tasks


class TestTaskRegistry(unittest.TestCase):
    def test_make_returns_the_named_task(self):
        self.assertEqual(tasks.make("arm-reach", seed=0).name, "arm-reach")
        self.assertEqual(tasks.make("cartpole-swingup", seed=0).name,
                         "cartpole-swingup")

    def test_make_unknown_task_raises(self):
        with self.assertRaises(KeyError):
            tasks.make("moon-walk")

    def test_registry_lists_both_tasks(self):
        self.assertEqual(set(tasks.TASKS),
                         {"cartpole-swingup", "arm-reach"})


class TestGymStyleApi(unittest.TestCase):
    def test_reset_returns_observe_dict(self):
        obs = tasks.make("arm-reach", seed=0).reset()
        self.assertIsInstance(obs, dict)
        self.assertIn("hand_error_m", obs)
        self.assertIn("target", obs)

    def test_step_advances_clock_and_eventually_terminates(self):
        env = tasks.make("arm-reach", seed=0)
        env.reset()
        first_t = env.t
        env.step()
        self.assertGreater(env.t, first_t)
        # The horizon guarantees termination even with no controller progress.
        report = env.run()
        self.assertTrue(env.done)
        self.assertGreaterEqual(report["sim_seconds"], env.horizon - 1e-6)

    def test_reset_is_repeatable(self):
        env = tasks.make("cartpole-swingup", controller="energy", seed=7)
        env.reset()
        for _ in range(100):
            env.step()
        self.assertGreater(env.t, 0.0)
        env.reset()
        self.assertEqual(env.t, 0.0)
        self.assertFalse(env.done)

    def test_report_has_the_documented_keys(self):
        rep = tasks.make("arm-reach", seed=0).run()
        for key in ("task", "robot", "sim_seconds", "mujoco_steps",
                    "reward", "success", "detail"):
            self.assertIn(key, rep)

    def test_controller_receives_task_and_returns_action(self):
        # A controller is a callable task -> action. Use a known one and check
        # the arm holds a steady position-target action of the right size.
        env = tasks.make("arm-reach", seed=0)
        act = tasks.damped_ls_ik(env)
        self.assertEqual(np.asarray(act).shape, (env.scene.model.nu,))


class TestControllers(unittest.TestCase):
    def test_energy_swingup_output_is_one_clipped_actuator(self):
        env = tasks.make("cartpole-swingup", controller="energy", seed=3)
        env.reset()
        for _ in range(500):
            env.step()                       # exercise the controller for a while
        a = tasks.energy_swingup(env)
        self.assertEqual(np.asarray(a).shape, (1,))   # cartpole has one actuator
        self.assertTrue(np.all(np.abs(a) <= 6.0 + 1e-9))  # clip(-60,60)/10

    def test_ik_drives_arm_reach_toward_target(self):
        # The shipped IK controller must make the hand get closer than it started.
        env = tasks.make("arm-reach", seed=1)
        env.reset()
        start = env._err()
        for _ in range(2000):
            if env.done:
                break
            env.step()
        self.assertLess(env._err(), start)


if __name__ == "__main__":
    unittest.main()
