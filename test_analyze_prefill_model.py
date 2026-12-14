"""GPU-free tests for the Version 1 prefill performance model."""

from __future__ import annotations

import unittest

import analyze_prefill_model as model


class PairCountingTest(unittest.TestCase):
    def test_chunked_global_pairs_equal_one_shot_pairs(self) -> None:
        prompt_tokens = 23
        pairs = sum(
            model.causal_chunk_pairs(chunk, history)
            for chunk, history in model.chunk_schedule(prompt_tokens, token_budget=7)
        )
        self.assertEqual(pairs, prompt_tokens * (prompt_tokens + 1) // 2)

    def test_global_chunk_separates_history_and_internal_pairs(self) -> None:
        self.assertEqual(model.causal_chunk_pairs(chunk_tokens=6, history_tokens=4), 45)

    def test_sliding_chunk_is_difference_of_cumulative_work(self) -> None:
        self.assertEqual(
            model.sliding_chunk_pairs(chunk_tokens=3, history_tokens=5, window=4),
            12,
        )


class ArchitectureWorkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.layer = model.LayerSpec(
            index=0,
            attention_type="global",
            hidden_size=4,
            query_heads=2,
            kv_heads=1,
            head_dim=2,
            intermediate_size=8,
            has_kv_projections=True,
        )

    def test_projection_flops_include_qkv_and_output(self) -> None:
        # Q width=4, K/V width=2 each: QKV output width=8.
        # 2*3*4*8 + 2*3*4*4 = 288 FLOPs.
        self.assertEqual(self.layer.projection_flops(tokens=3), 288)

    def test_shared_kv_layer_projects_queries_only(self) -> None:
        shared = model.LayerSpec(
            **{
                **self.layer.__dict__,
                "has_kv_projections": False,
            }
        )
        self.assertEqual(shared.projection_flops(tokens=3), 192)

    def test_gated_mlp_flops_cover_three_projections(self) -> None:
        self.assertEqual(self.layer.mlp_flops(tokens=3), 576)

    def test_attention_flops_cover_qk_and_probability_v(self) -> None:
        self.assertEqual(self.layer.attention_flops(pairs=10), 160)


class EffectiveModelTest(unittest.TestCase):
    def test_curve_interpolates_in_log_token_space(self) -> None:
        curve = model.Curve(((1, 10.0), (4, 30.0)))
        self.assertEqual(curve.value_at(2), 20.0)
        self.assertEqual(curve.value_at(1), 10.0)
        self.assertEqual(curve.value_at(8), 30.0)

    def test_predictor_sums_actual_chunk_shapes(self) -> None:
        architecture = model.ModelArchitecture(
            model="test",
            revision="test",
            sliding_window=4,
            layers=(
                model.LayerSpec(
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
        constant_rate = model.Curve(((1, 1.0), (4, 1.0)))
        performance_model = model.EffectiveRateModel(
            architecture=architecture,
            token_budget=4,
            projection_tflops=constant_rate,
            mlp_tflops=constant_rate,
            global_attention_tflops=constant_rate,
            # This architecture has no sliding layers, so its FLOP count is zero.
            sliding_attention_tflops=constant_rate,
            other_model_ms=model.Curve(((1, 2.0), (4, 2.0))),
            request_overhead_ms=1.0,
        )

        prediction = performance_model.predict_request(prompt_tokens=6)
        self.assertEqual(prediction["pass_count"], 2)
        self.assertEqual(
            [
                (item["chunk_tokens"], item["history_tokens"])
                for item in prediction["passes"]
            ],
            [(4, 0), (2, 4)],
        )
        self.assertEqual(prediction["category_ms"]["Other"], 5.0)


if __name__ == "__main__":
    unittest.main()
