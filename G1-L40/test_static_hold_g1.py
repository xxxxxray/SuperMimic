import unittest
from types import SimpleNamespace

import numpy as np

from static_hold_g1 import COUNT, KICK, STEPS, summarize, validate_reference


class TestStaticHold(unittest.TestCase):
    def setUp(self):
        self.trace = np.zeros((COUNT, STEPS, 6))
        self.trace[:, :, 4:] = [.8, -1.]

    def test_no_push_control(self):
        self.trace[:, :, 0] = np.arange(STEPS) / 50
        self.trace[:, :, 2] = 1.
        result = summarize(self.trace, False)
        self.assertEqual(result["pre_speed_median"], 1.)
        self.assertEqual(result["settled"], 0)
        self.assertAlmostEqual(result["path_median_m"], 11.98)
        self.assertIsNone(result["rows"][0]["settle_s"])

    def test_settle_and_fall(self):
        self.trace[0, KICK:KICK+10, 2] = .2
        self.trace[0, KICK+19, 3] = .03
        self.trace[1, -1, 2] = .1
        self.trace[2, KICK-1, 4] = .3
        self.trace[3, KICK+10, 5] = -.1
        result = summarize(self.trace, True)
        self.assertEqual(result["fell"], 2)
        self.assertEqual(result["fell_before_kick"], 1)
        self.assertEqual(result["settled"], 37)
        self.assertEqual(result["rows"][0]["settle_s"], .4)
        self.assertIsNone(result["rows"][2]["settle_s"])
        self.assertEqual(result["rows"][-1]["speed"], 4.)
        self.assertEqual(result["rows"][-1]["direction_deg"], 315)

    def test_no_incomplete_results(self):
        with self.assertRaises(ValueError):
            summarize(self.trace[:, :-1], False)
        self.trace[1, 20, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize(self.trace, True)

    def test_reject_moving_reference(self):
        data = {"joint_pos": np.ones((650, 29)), "joint_vel": np.zeros((650, 29))}
        lib = SimpleNamespace(names=["single"], clip=lambda _: data)
        validate_reference(lib)
        data["joint_vel"][:] = 1
        with self.assertRaises(ValueError):
            validate_reference(lib)
        data["joint_vel"][:] = 0
        data["joint_pos"][5] *= 2
        with self.assertRaises(ValueError):
            validate_reference(lib)


if __name__ == "__main__":
    unittest.main()
