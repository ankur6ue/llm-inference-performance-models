import math
import unittest

from run_decode_model import bracket, predict


class DecodeInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {"concurrency": b, "context_tokens": s,
             "median_mean_itl_ms": 2 * math.log2(b) + 3 * math.log2(s)}
            for b in (1, 4) for s in (1024, 4096)
        ]

    def test_measured_point_and_log_interpolation(self):
        self.assertAlmostEqual(predict(self.cases, 1, 1024), 30)
        self.assertAlmostEqual(predict(self.cases, 2, 2048), 35)

    def test_out_of_bounds_are_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.cases, 8, 2048)

    def test_missing_grid_corner_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete grid"):
            predict(self.cases[:-1], 2, 2048)

    def test_single_point_grid(self):
        self.assertEqual(bracket([4], 4), (4, 4, 0.0))


if __name__ == "__main__":
    unittest.main()
