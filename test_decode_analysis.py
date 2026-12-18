"""GPU-free checks for the decode fit and profiler helpers."""

import sqlite3
import sys
import unittest
from importlib.metadata import distributions
from pathlib import Path
from unittest.mock import patch

from fit_itl import fit
from summarize_systems import METRICS, sample_windows


class DecodeAnalysisTests(unittest.TestCase):
    def test_interior_fit_excludes_the_held_out_point(self):
        cases = [
            {"context_tokens": 1024 * length, "median_mean_itl_ms": latency}
            for length, latency in [(1, 5), (2, 9), (4, 8)]
        ]
        _, points = fit(1, cases)
        # The two endpoints imply ITL = 4 + length, regardless of the 9 ms observation.
        self.assertAlmostEqual(points[1]["held_out_ms"], 6)
        self.assertIsNone(points[0]["held_out_ms"])
        self.assertIsNone(points[-1]["held_out_ms"])

    def test_device_average_excludes_suffix_and_gaps(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE GPU_METRICS (typeId, metricId, timestamp, value)")
            db.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (typeId, metricId, metricName)")
            for i, name in enumerate(METRICS):
                db.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1, ?, ?)",
                           (i, name + " [Throughput %]"))
                for t, value in enumerate([100, 20, 90, 40]):
                    db.execute("INSERT INTO GPU_METRICS VALUES (1, ?, ?, ?)", (i, t * 100_000, value))
            result = sample_windows(db, [(100_000, 150_000), (300_000, 350_000)])
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["SMs Active %"], 30)
        self.assertEqual(result["SMs Active incl. gaps %"], 50)

    def test_unsplit_plugin_is_discoverable_without_installing_it(self):
        # Match the server's experiment-only PYTHONPATH. Loading the entry
        # point does not import vLLM or invoke the override.
        folder = str(Path(__file__).resolve().parent / "triton_2d_plugin")
        with patch.object(sys, "path", [folder, *sys.path]):
            plugins = [ep for dist in distributions(path=[folder]) for ep in dist.entry_points
                       if ep.group == "vllm.general_plugins" and ep.name == "force_triton_2d"]
            self.assertEqual(len(plugins), 1)
            self.assertTrue(callable(plugins[0].load()))


if __name__ == "__main__":
    unittest.main()
