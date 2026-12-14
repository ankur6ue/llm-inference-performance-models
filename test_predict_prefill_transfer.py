"""GPU-free tests for cross-model prefill prediction."""

from __future__ import annotations

import json
import unittest

from analyze_prefill_model import Curve, EffectiveRateModel, LayerSpec, ModelArchitecture
from predict_prefill_transfer import DEFAULT_MANIFEST, load_transfer_model, summarize_prediction


class TransferSensitivityTest(unittest.TestCase):
    def test_only_model_other_time_is_scaled(self) -> None:
        architecture = ModelArchitecture(
            model="test",
            revision="test",
            sliding_window=4,
            layers=(
                LayerSpec(
                    index=0,
                    attention_type="global",
                    hidden_size=4,
                    query_heads=2,
                    kv_heads=1,
                    head_dim=2,
                    intermediate_size=8,
                    has_kv_projections=True,
                ),
            ),
        )
        constant_rate = Curve(((1, 1.0), (4, 1.0)))
        performance_model = EffectiveRateModel(
            architecture=architecture,
            token_budget=4,
            projection_tflops=constant_rate,
            mlp_tflops=constant_rate,
            global_attention_tflops=constant_rate,
            sliding_attention_tflops=constant_rate,
            other_model_ms=Curve(((1, 2.0), (4, 2.0))),
            request_overhead_ms=1.0,
        )

        # Six tokens create two passes. Their Other model work is 2 * 2 ms,
        # while the 1 ms request overhead is paid only once.
        prediction = summarize_prediction(performance_model, 6, [1.0, 2.0])
        totals = prediction["total_kernel_ms_by_other_scale"]

        self.assertEqual(prediction["other_model_ms"], 4.0)
        self.assertEqual(prediction["token_budget"], 4)
        self.assertEqual(prediction["category_ms"]["Other"], 5.0)
        self.assertEqual(totals["2.0"] - totals["1.0"], 4.0)

    def test_bundled_manifest_and_chunk_budget_override(self) -> None:
        manifest = json.loads(DEFAULT_MANIFEST.read_text())
        architecture = ModelArchitecture(
            model="test", revision="test", sliding_window=4,
            layers=(LayerSpec(
                index=0, attention_type="global", hidden_size=4,
                query_heads=2, kv_heads=1, head_dim=2,
                intermediate_size=8, has_kv_projections=True,
            ),),
        )
        default_model = load_transfer_model(manifest, architecture)
        override_model = load_transfer_model(manifest, architecture, token_budget=128)
        self.assertEqual(default_model.token_budget, 16384)
        self.assertEqual(override_model.token_budget, 128)
        self.assertEqual(override_model.predict_request(300)["pass_count"], 3)


if __name__ == "__main__":
    unittest.main()
