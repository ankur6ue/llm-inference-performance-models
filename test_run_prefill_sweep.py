"""Small, GPU-free tests for the prefill sweep's attribution logic."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import run_prefill_sweep as sweep


class KernelClassificationTest(unittest.TestCase):
    def test_projection_gemm_uses_module_path(self) -> None:
        category, layer = sweep.classify_kernel(
            "cutlass_bf16_gemm",
            ("Gemma4ForCausalLM.model.layers.4.self_attn.qkv_proj",),
        )
        self.assertEqual(category, "Attention projection GEMMs")
        self.assertEqual(layer, 4)

    def test_mlp_gemm_uses_module_path(self) -> None:
        category, layer = sweep.classify_kernel(
            "cutlass_bf16_gemm",
            ("Gemma4ForCausalLM.model.layers.6.mlp.gate_up_proj",),
        )
        self.assertEqual(category, "MLP GEMMs")
        self.assertEqual(layer, 6)

    def test_attention_uses_layer_type(self) -> None:
        global_category, _ = sweep.classify_kernel(
            "kernel_unified_attention",
            ("Gemma4ForCausalLM.model.layers.4.self_attn.attn",),
        )
        sliding_category, _ = sweep.classify_kernel(
            "kernel_unified_attention",
            ("Gemma4ForCausalLM.model.layers.3.self_attn.attn",),
        )
        self.assertEqual(global_category, "Global attention")
        self.assertEqual(sliding_category, "Sliding attention")

    def test_attention_layout_can_change_with_checkpoint(self) -> None:
        global_category, _ = sweep.classify_kernel(
            "kernel_unified_attention",
            ("Gemma4ForCausalLM.model.layers.5.self_attn.attn",),
            frozenset({5}),
        )
        sliding_category, _ = sweep.classify_kernel(
            "kernel_unified_attention",
            ("Gemma4ForCausalLM.model.layers.4.self_attn.attn",),
            frozenset({5}),
        )
        self.assertEqual(global_category, "Global attention")
        self.assertEqual(sliding_category, "Sliding attention")


class AttentionWorkTest(unittest.TestCase):
    def test_sliding_pairs_is_causal_below_window(self) -> None:
        self.assertEqual(sweep.sliding_pairs(4, window=8), 10)

    def test_sliding_pairs_is_linear_above_window(self) -> None:
        self.assertEqual(sweep.sliding_pairs(8, window=4), 26)
        self.assertEqual(
            sweep.sliding_pairs(9, window=4) - sweep.sliding_pairs(8, window=4),
            4,
        )


class GpuMetricsTest(unittest.TestCase):
    def test_missing_and_empty_metrics_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.sqlite"
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE other_table (value INTEGER)")
            with self.assertRaisesRegex(RuntimeError, "no GPU_METRICS table"):
                sweep.require_gpu_metrics(path)
            with sqlite3.connect(path) as connection:
                connection.execute("CREATE TABLE GPU_METRICS (value INTEGER)")
            with self.assertRaisesRegex(RuntimeError, "no GPU metric samples"):
                sweep.require_gpu_metrics(path)
            with sqlite3.connect(path) as connection:
                connection.execute("INSERT INTO GPU_METRICS VALUES (1)")
            sweep.require_gpu_metrics(path)


if __name__ == "__main__":
    unittest.main()
