#!/usr/bin/env python3
"""Apply Version 1 effective-rate curves to another Gemma 4 architecture.

This script reads the calibrated ``model.json`` written by
``analyze_prefill_model.py``. It downloads only the target model's small Hugging
Face config, calculates that architecture's work, and reuses the measured RTX
5090 effective-rate curves. It does not load model weights or use the GPU.

Cross-model transfer is an estimate, not a new measurement. In particular,
matrix shapes can change kernel efficiency. The source model's ``Other`` curve
also has no architecture formula, so the report includes a simple sensitivity
calculation in addition to the direct Version 1 prediction.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from analyze_prefill_model import (
    Curve,
    EffectiveRateModel,
    ModelArchitecture,
    architecture_summary,
    format_tokens,
    load_architecture,
)


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "calibration" / "e2b-rtx5090-prefill.json"
DEFAULT_TARGET_MODEL = "google/gemma-4-E4B-it"
DEFAULT_TARGET_REVISION = "ee0ef6023621cff504d758262d4e04895a5af4a2"
DEFAULT_PROMPT_LENGTHS = (1024, 2048, 8192, 16384, 32768)

CORE_CATEGORIES = (
    "Attention projection GEMMs",
    "MLP GEMMs",
    "Sliding attention",
    "Global attention",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Version 1 model.json produced by analyze_prefill_model.py",
    )
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--target-revision", default=DEFAULT_TARGET_REVISION)
    parser.add_argument(
        "--prompt-lengths",
        type=int,
        nargs="+",
        default=list(DEFAULT_PROMPT_LENGTHS),
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        help="Override the calibration's chunk budget for prediction",
    )
    parser.add_argument(
        "--other-scales",
        type=float,
        nargs="+",
        default=[1.0, 1.5, 2.0],
        help=(
            "Sensitivity multipliers for model work in the unmodeled Other "
            "category; request-level overhead is not scaled"
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="Output path without an extension; defaults to results/predictions/",
    )
    parser.add_argument(
        "--actual-results",
        type=Path,
        help="Optional run_prefill_sweep.py results.json for measured comparison",
    )
    return parser.parse_args()


def curve_from_manifest(calibration: dict[str, Any], name: str) -> Curve:
    """Rebuild one interpolation curve from the JSON representation."""
    return Curve(
        tuple(
            (int(point["chunk_tokens"]), float(point["value"]))
            for point in calibration[name]
        )
    )


def load_transfer_model(
    manifest: dict[str, Any],
    target: ModelArchitecture,
    token_budget: int | None = None,
) -> EffectiveRateModel:
    """Pair source-GPU rate curves with the target architecture."""
    calibration = manifest["calibration"]
    return EffectiveRateModel(
        architecture=target,
        token_budget=int(manifest["token_budget"]) if token_budget is None else token_budget,
        projection_tflops=curve_from_manifest(calibration, "projection_tflops"),
        mlp_tflops=curve_from_manifest(calibration, "mlp_tflops"),
        global_attention_tflops=curve_from_manifest(
            calibration,
            "global_attention_tflops",
        ),
        sliding_attention_tflops=curve_from_manifest(
            calibration,
            "sliding_attention_tflops",
        ),
        other_model_ms=curve_from_manifest(calibration, "other_model_ms"),
        request_overhead_ms=float(calibration["request_overhead_ms"]),
    )


def summarize_prediction(
    model: EffectiveRateModel,
    prompt_tokens: int,
    other_scales: list[float],
) -> dict[str, Any]:
    """Add an explicit sensitivity calculation to the direct prediction."""
    prediction = model.predict_request(prompt_tokens)
    category_ms = prediction["category_ms"]
    core_ms = sum(float(category_ms[name]) for name in CORE_CATEGORIES)

    # EffectiveRateModel adds this once per request. The remaining Other work
    # is paid once per model pass and is the part we vary for sensitivity.
    request_overhead_ms = model.request_overhead_ms
    other_model_ms = float(category_ms["Other"]) - request_overhead_ms
    totals = {
        str(scale): core_ms + scale * other_model_ms + request_overhead_ms
        for scale in other_scales
    }

    return {
        **prediction,
        "token_budget": model.token_budget,
        "core_category_ms": core_ms,
        "other_model_ms": other_model_ms,
        "request_overhead_ms": request_overhead_ms,
        "total_kernel_ms_by_other_scale": totals,
    }


def output_prefix(args: argparse.Namespace, manifest_path: Path) -> Path:
    if args.output_prefix:
        return args.output_prefix.expanduser().resolve()
    slug = re.sub(r"[^a-z0-9]+", "-", args.target_model.lower()).strip("-")
    return HERE / "results" / "predictions" / f"{slug}-transfer"


def source_attention_flops_per_pair(
    architecture: dict[str, Any],
    attention_type: str,
) -> int:
    """Sum useful QK and probability-times-V work over one layer group."""
    return sum(
        4 * int(layer["query_heads"]) * int(layer["head_dim"])
        for layer in architecture["layers"]
        if layer["attention_type"] == attention_type
    )


def percent_error(predicted: float, measured: float) -> float:
    return 100.0 * (predicted - measured) / measured


def build_validation_rows(
    results_path: Path,
    target: ModelArchitecture,
    token_budget: int,
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match predictions to a completed sweep and calculate signed errors."""
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not results.get("complete"):
        raise ValueError(f"actual-results sweep is incomplete: {results_path}")
    if results["model"] != target.model or results["revision"] != target.revision:
        raise ValueError("actual-results model or revision does not match target")
    if int(results["settings"]["token_budget"]) != token_budget:
        raise ValueError("actual-results token budget does not match source model")

    cases = {int(case["prompt_tokens"]): case for case in results["cases"]}
    rows: list[dict[str, Any]] = []
    for prediction in predictions:
        prompt_tokens = int(prediction["prompt_tokens"])
        if prompt_tokens not in cases:
            raise ValueError(f"actual-results has no L={prompt_tokens} case")
        case = cases[prompt_tokens]
        measured_category = case["category_ms_per_request"]
        predicted_category = prediction["category_ms"]
        category_errors = {
            category: percent_error(
                float(predicted_category[category]),
                float(measured_category[category]),
            )
            for category in (*CORE_CATEGORIES, "Other")
        }
        measured_total = float(case["total_kernel_ms_per_request"])
        predicted_total = float(prediction["total_kernel_ms"])
        requests = case["measured_requests"]
        rows.append(
            {
                "prompt_tokens": prompt_tokens,
                "predicted_category_ms": predicted_category,
                "measured_category_ms": measured_category,
                "category_error_percent": category_errors,
                "predicted_total_kernel_ms": predicted_total,
                "measured_total_kernel_ms": measured_total,
                "total_error_percent": percent_error(predicted_total, measured_total),
                "measured_server_ttft_ms": sum(
                    float(request["server_ttft_ms"]) for request in requests
                )
                / len(requests),
                "measured_client_e2e_ms": sum(
                    float(request["client_e2e_ms"]) for request in requests
                )
                / len(requests),
            }
        )
    return rows


def write_markdown(
    path: Path,
    manifest: dict[str, Any],
    target: ModelArchitecture,
    predictions: list[dict[str, Any]],
    other_scales: list[float],
    validation: list[dict[str, Any]],
) -> None:
    source = manifest["architecture"]
    target_work = target.work_for_pass(1, 0)
    lines = [
        "# Cross-Model Prefill Prediction",
        "",
        f"- Source architecture: `{source['model']}` (see the source manifest for calibration)",
        f"- Target architecture: `{target.model}` at revision `{target.revision}`",
        f"- Target decoder: {len(target.layers)} layers "
        f"({len(target.global_layers)} global, {len(target.sliding_layers)} sliding)",
        f"- vLLM prefill token budget: {predictions[0]['token_budget']:,}",
        "- Output metric: summed CUDA kernel duration for one isolated request",
        "",
        "## Architecture Work",
        "",
        "| Quantity | Source | Target | Ratio |",
        "|---|---:|---:|---:|",
    ]
    work_fields = (
        ("Projection FLOP/token", "projection_flops_per_token", target_work.projection_flops),
        ("MLP FLOP/token", "mlp_flops_per_token", target_work.mlp_flops),
        (
            "Global-attention FLOP/pair",
            None,
            target_work.global_attention_flops,
        ),
        (
            "Sliding-attention FLOP/pair",
            None,
            target_work.sliding_attention_flops,
        ),
    )
    for label, source_key, target_value in work_fields:
        if source_key is not None:
            source_value = int(source[source_key])
        else:
            attention_type = "global" if label.startswith("Global") else "sliding"
            source_value = source_attention_flops_per_pair(source, attention_type)
        lines.append(
            f"| {label} | {source_value:,} | {target_value:,} | "
            f"{target_value / source_value:.3f}x |"
        )

    scale_headers = " | ".join(f"Total, Other {scale:g}x" for scale in other_scales)
    scale_rules = "|".join("---:" for _ in other_scales)
    lines.extend(
        [
            "",
            "## Predictions",
            "",
            "All times are milliseconds. `Other 1x` is the direct Version 1 transfer.",
            "Larger multipliers are sensitivity checks, not confidence bounds.",
            "",
            "| Prompt | Projection | MLP | Sliding attention | Global attention | Other 1x | "
            + scale_headers
            + " |",
            "|---:|---:|---:|---:|---:|---:|" + scale_rules + "|",
        ]
    )
    for prediction in predictions:
        category = prediction["category_ms"]
        totals = prediction["total_kernel_ms_by_other_scale"]
        scale_values = " | ".join(
            f"{totals[str(scale)]:.2f}" for scale in other_scales
        )
        lines.append(
            f"| {format_tokens(prediction['prompt_tokens'])} | "
            f"{category['Attention projection GEMMs']:.2f} | "
            f"{category['MLP GEMMs']:.2f} | "
            f"{category['Sliding attention']:.2f} | "
            f"{category['Global attention']:.2f} | "
            f"{category['Other']:.2f} | {scale_values} |"
        )

    if validation:
        lines.extend(
            [
                "",
                "## Actual Validation",
                "",
                "The error is `(predicted - measured) / measured`; positive values",
                "mean Version 1 overpredicted. TTFT may include CPU gaps and queueing.",
                "",
                "| Prompt | Predicted kernel ms | Measured kernel ms | Error | Measured TTFT ms |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for row in validation:
            lines.append(
                f"| {format_tokens(row['prompt_tokens'])} | "
                f"{row['predicted_total_kernel_ms']:.2f} | "
                f"{row['measured_total_kernel_ms']:.2f} | "
                f"{row['total_error_percent']:+.2f}% | "
                f"{row['measured_server_ttft_ms']:.2f} |"
            )

        lines.extend(
            [
                "",
                "### Category Error",
                "",
                "| Prompt | Projection | MLP | Sliding attention | Global attention | Other |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in validation:
            errors = row["category_error_percent"]
            lines.append(
                f"| {format_tokens(row['prompt_tokens'])} | "
                f"{errors['Attention projection GEMMs']:+.2f}% | "
                f"{errors['MLP GEMMs']:+.2f}% | "
                f"{errors['Sliding attention']:+.2f}% | "
                f"{errors['Global attention']:+.2f}% | "
                f"{errors['Other']:+.2f}% |"
            )
        lines.extend(
            [
                "",
                "Total error can conceal cancellation between category errors.",
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Projection, MLP, and attention FLOPs use the target architecture.",
            "- Effective TFLOP/s curves are reused unchanged from the source calibration.",
            "- Different matrix shapes and KV traffic can change the target's effective rates.",
            "- The direct estimate reuses source Other time; sensitivity columns scale only that model work.",
            "- Queueing, CPU gaps, and production CUDA-graph behavior remain outside Version 1.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if any(length < 1 for length in args.prompt_lengths):
        raise ValueError("prompt lengths must be positive")
    if any(scale <= 0 for scale in args.other_scales):
        raise ValueError("Other multipliers must be positive")
    if args.token_budget is not None and args.token_budget < 1:
        raise ValueError("Token budget must be positive")

    manifest_path = args.model_manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    print(f"Loading config only for {args.target_model}...")
    target = load_architecture(
        args.target_model,
        args.target_revision,
        local_files_only=False,
    )
    model = load_transfer_model(manifest, target, args.token_budget)
    predictions = [
        summarize_prediction(model, length, args.other_scales)
        for length in sorted(set(args.prompt_lengths))
    ]
    validation: list[dict[str, Any]] = []
    actual_results_path: Path | None = None
    if args.actual_results:
        actual_results_path = args.actual_results.expanduser().resolve()
        validation = build_validation_rows(
            actual_results_path,
            target,
            model.token_budget,
            predictions,
        )

    prefix = output_prefix(args, manifest_path)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    markdown_path = prefix.with_suffix(".md")
    result = {
        "schema_version": 1,
        "description": "Cross-model transfer of Version 1 effective rates",
        "source_manifest": str(manifest_path),
        "source_architecture": manifest["architecture"],
        "target_architecture": architecture_summary(target),
        "other_scales": args.other_scales,
        "predictions": predictions,
        "actual_results": str(actual_results_path) if actual_results_path else None,
        "validation": validation,
        "assumptions": [
            "Target FLOPs are calculated from the target Gemma 4 config.",
            "Source effective-rate curves transfer unchanged to the target.",
            "The rate transfer does not separately correct for changes in KV traffic.",
            "The 1x result reuses source Other model time and request overhead.",
            "Other sensitivity scales model work but not once-per-request overhead.",
            "Predictions are summed CUDA kernel duration, not serving TTFT.",
        ],
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown(
        markdown_path,
        manifest,
        target,
        predictions,
        args.other_scales,
        validation,
    )

    print(f"JSON: {json_path}")
    print(f"Report: {markdown_path}")
    for prediction in predictions:
        direct = prediction["total_kernel_ms_by_other_scale"]["1.0"]
        print(f"  L={prediction['prompt_tokens']:>6}: {direct:.2f} ms")
    if validation:
        print("Validation:")
        for row in validation:
            print(
                f"  L={row['prompt_tokens']:>6}: measured "
                f"{row['measured_total_kernel_ms']:.2f} ms, error "
                f"{row['total_error_percent']:+.2f}%"
            )


if __name__ == "__main__":
    main()
