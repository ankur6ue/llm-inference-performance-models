#!/usr/bin/env python3
"""Build the Version 1 prefill-time model from an existing Nsight sweep.

The collection script records one Nsight Systems trace per prompt length.  This
script performs the next, GPU-free stage of the experiment:

1. Split every request trace into individual vLLM model passes.
2. Calculate useful GEMM and attention FLOPs from the model architecture.
3. Divide FLOPs by categorized CUDA kernel time to obtain effective rates.
4. Calibrate rate curves using only prompts that fit in one model pass.
5. Predict longer, chunked prompts one pass at a time.

"Effective" is intentional.  Kernel time includes weight and activation
traffic, cache behavior, softmax, masking, and fused work.  Version 1 does not
try to separate those effects; that is the purpose of a later roofline model.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import csv
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import run_prefill_sweep as sweep


MODEL_FORWARD_KEYS = ("input_ids", "inputs_embeds")


@dataclass(frozen=True)
class LayerSpec:
    """Dimensions needed to count useful work in one decoder layer."""

    index: int
    attention_type: str
    hidden_size: int
    query_heads: int
    kv_heads: int
    head_dim: int
    intermediate_size: int
    has_kv_projections: bool

    @property
    def query_width(self) -> int:
        return self.query_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    def projection_flops(self, tokens: int) -> int:
        """Q/K/V (or Q-only) plus attention-output projection FLOPs."""
        qkv_width = self.query_width
        if self.has_kv_projections:
            qkv_width += 2 * self.kv_width

        qkv = 2 * tokens * self.hidden_size * qkv_width
        output = 2 * tokens * self.query_width * self.hidden_size
        return qkv + output

    def mlp_flops(self, tokens: int) -> int:
        """Gate, up, and down projection FLOPs for a gated dense MLP."""
        gate_and_up = 4 * tokens * self.hidden_size * self.intermediate_size
        down = 2 * tokens * self.intermediate_size * self.hidden_size
        return gate_and_up + down

    def attention_flops(self, pairs: int) -> int:
        """Useful QK and probability-times-V FLOPs for this layer."""
        return 4 * pairs * self.query_width


@dataclass(frozen=True)
class ModelArchitecture:
    """The text-decoder architecture used by the performance model."""

    model: str
    revision: str
    sliding_window: int
    layers: tuple[LayerSpec, ...]

    @property
    def global_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.attention_type == "global")

    @property
    def sliding_layers(self) -> tuple[LayerSpec, ...]:
        return tuple(layer for layer in self.layers if layer.attention_type == "sliding")

    def work_for_pass(self, chunk_tokens: int, history_tokens: int) -> "PassWork":
        global_pairs = causal_chunk_pairs(chunk_tokens, history_tokens)
        sliding_pairs_count = sliding_chunk_pairs(
            chunk_tokens,
            history_tokens,
            self.sliding_window,
        )

        return PassWork(
            projection_flops=sum(
                layer.projection_flops(chunk_tokens) for layer in self.layers
            ),
            mlp_flops=sum(layer.mlp_flops(chunk_tokens) for layer in self.layers),
            global_attention_flops=sum(
                layer.attention_flops(global_pairs) for layer in self.global_layers
            ),
            sliding_attention_flops=sum(
                layer.attention_flops(sliding_pairs_count)
                for layer in self.sliding_layers
            ),
            global_pairs_per_layer=global_pairs,
            sliding_pairs_per_layer=sliding_pairs_count,
        )


@dataclass(frozen=True)
class PassWork:
    projection_flops: int
    mlp_flops: int
    global_attention_flops: int
    sliding_attention_flops: int
    global_pairs_per_layer: int
    sliding_pairs_per_layer: int


@dataclass(frozen=True)
class ForwardRange:
    """One top-level model invocation on the CUDA-launching CPU thread."""

    start_ns: int
    end_ns: int
    global_tid: int
    chunk_tokens: int


@dataclass
class PassMetrics:
    """Measured CUDA work assigned to one vLLM model pass."""

    prompt_tokens: int
    pass_index: int
    chunk_tokens: int
    history_tokens: int
    category_ns: dict[str, int]
    category_kernel_counts: dict[str, int]
    gpu_start_ns: int | None = None
    gpu_end_ns: int | None = None

    def category_ms(self, category: str) -> float:
        return self.category_ns[category] / 1_000_000.0

    @property
    def total_kernel_ms(self) -> float:
        return sum(self.category_ns.values()) / 1_000_000.0

    @property
    def gpu_span_ms(self) -> float:
        if self.gpu_start_ns is None or self.gpu_end_ns is None:
            return 0.0
        return (self.gpu_end_ns - self.gpu_start_ns) / 1_000_000.0


@dataclass(frozen=True)
class RequestTrace:
    prompt_tokens: int
    passes: tuple[PassMetrics, ...]
    unassigned_ns: dict[str, int]

    @property
    def unassigned_ms(self) -> float:
        return sum(self.unassigned_ns.values()) / 1_000_000.0


@dataclass(frozen=True)
class Curve:
    """A small log-token interpolation table.

    Prompt and chunk sizes span powers of two, so interpolation in log2(tokens)
    is easier to interpret than a high-order fitted polynomial.  Values outside
    the calibrated interval are clamped instead of silently extrapolated.
    """

    points: tuple[tuple[int, float], ...]

    def value_at(self, tokens: int) -> float:
        if tokens < 1:
            raise ValueError("tokens must be positive")
        if not self.points:
            raise ValueError("curve contains no calibration points")
        if tokens <= self.points[0][0]:
            return self.points[0][1]
        if tokens >= self.points[-1][0]:
            return self.points[-1][1]

        sizes = [size for size, _ in self.points]
        upper = bisect.bisect_right(sizes, tokens)
        x0, y0 = self.points[upper - 1]
        x1, y1 = self.points[upper]
        fraction = (math.log2(tokens) - math.log2(x0)) / (
            math.log2(x1) - math.log2(x0)
        )
        return y0 + fraction * (y1 - y0)


@dataclass(frozen=True)
class EffectiveRateModel:
    """Version 1 rate curves calibrated on single-pass requests."""

    architecture: ModelArchitecture
    token_budget: int
    projection_tflops: Curve
    mlp_tflops: Curve
    global_attention_tflops: Curve
    sliding_attention_tflops: Curve
    other_model_ms: Curve
    request_overhead_ms: float

    def predict_pass(self, chunk_tokens: int, history_tokens: int) -> dict[str, float]:
        work = self.architecture.work_for_pass(chunk_tokens, history_tokens)
        return {
            "Attention projection GEMMs": flops_to_ms(
                work.projection_flops,
                self.projection_tflops.value_at(chunk_tokens),
            ),
            "MLP GEMMs": flops_to_ms(
                work.mlp_flops,
                self.mlp_tflops.value_at(chunk_tokens),
            ),
            "Sliding attention": flops_to_ms(
                work.sliding_attention_flops,
                self.sliding_attention_tflops.value_at(chunk_tokens),
            ),
            "Global attention": flops_to_ms(
                work.global_attention_flops,
                self.global_attention_tflops.value_at(chunk_tokens),
            ),
            "Other": self.other_model_ms.value_at(chunk_tokens),
        }

    def predict_request(self, prompt_tokens: int) -> dict[str, Any]:
        categories = {category: 0.0 for category in sweep.ALL_CATEGORIES}
        predicted_passes: list[dict[str, Any]] = []

        for pass_index, (chunk_tokens, history_tokens) in enumerate(
            chunk_schedule(prompt_tokens, self.token_budget),
            start=1,
        ):
            times = self.predict_pass(chunk_tokens, history_tokens)
            for category, value in times.items():
                categories[category] += value
            predicted_passes.append(
                {
                    "pass_index": pass_index,
                    "chunk_tokens": chunk_tokens,
                    "history_tokens": history_tokens,
                    "category_ms": times,
                }
            )

        # These kernels occur outside the top-level model-forward ranges.  They
        # are paid once per request, not once per chunk.
        categories["Other"] += self.request_overhead_ms
        return {
            "prompt_tokens": prompt_tokens,
            "pass_count": len(predicted_passes),
            "passes": predicted_passes,
            "category_ms": categories,
            "total_kernel_ms": sum(categories.values()),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_dir",
        type=Path,
        help="Completed run_prefill_sweep.py result directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <experiment_dir>/performance_model_v1",
    )
    parser.add_argument(
        "--predict-lengths",
        type=int,
        nargs="*",
        default=[],
        help="Additional prompt lengths to include in model.json",
    )
    return parser.parse_args()


def causal_chunk_pairs(chunk_tokens: int, history_tokens: int) -> int:
    """Causal pairs for new queries against history and their own chunk."""
    if chunk_tokens < 0 or history_tokens < 0:
        raise ValueError("token counts must not be negative")
    return (
        chunk_tokens * history_tokens
        + chunk_tokens * (chunk_tokens + 1) // 2
    )


def sliding_chunk_pairs(chunk_tokens: int, history_tokens: int, window: int) -> int:
    """Sliding-attention pairs contributed by one chunk.

    Taking the difference of the cumulative pair function handles both the
    initial causal ramp and the steady-state full window without a token loop.
    """
    if chunk_tokens < 0 or history_tokens < 0:
        raise ValueError("token counts must not be negative")
    return sweep.sliding_pairs(history_tokens + chunk_tokens, window) - sweep.sliding_pairs(
        history_tokens,
        window,
    )


def chunk_schedule(prompt_tokens: int, token_budget: int) -> list[tuple[int, int]]:
    """Return (new tokens, previous history) for an isolated request."""
    if prompt_tokens < 1 or token_budget < 1:
        raise ValueError("prompt length and token budget must be positive")
    schedule: list[tuple[int, int]] = []
    history = 0
    while history < prompt_tokens:
        chunk = min(token_budget, prompt_tokens - history)
        schedule.append((chunk, history))
        history += chunk
    return schedule


def flops_to_tflops(flops: int, milliseconds: float) -> float:
    if milliseconds <= 0:
        raise ValueError("kernel time must be positive")
    return flops / milliseconds / 1_000_000_000.0


def flops_to_ms(flops: int, tflops_per_second: float) -> float:
    if tflops_per_second <= 0:
        raise ValueError("effective throughput must be positive")
    return flops / tflops_per_second / 1_000_000_000.0


def load_architecture(
    model: str,
    revision: str,
    *,
    local_files_only: bool = True,
) -> ModelArchitecture:
    """Load a Hugging Face config and resolve every decoder layer.

    Trace analysis defaults to the local cache so it remains reproducible and
    never performs an unexpected network request. Cross-model prediction can
    opt into downloading the small config file; model weights are never read.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        model,
        revision=revision,
        local_files_only=local_files_only,
    )
    text = config.get_text_config()
    if getattr(text, "enable_moe_block", False):
        raise ValueError("Version 1 currently supports dense text models only")

    num_layers = int(text.num_hidden_layers)
    first_shared_layer = num_layers - int(getattr(text, "num_kv_shared_layers", 0))
    use_double_wide = bool(getattr(text, "use_double_wide_mlp", False))
    layers: list[LayerSpec] = []

    for index in range(num_layers):
        layer_config = text.per_layer_config[index]
        raw_type = str(text.layer_types[index])
        if raw_type == "full_attention":
            attention_type = "global"
        elif raw_type == "sliding_attention":
            attention_type = "sliding"
        else:
            raise ValueError(f"unsupported attention type in layer {index}: {raw_type}")

        shared = index >= first_shared_layer
        intermediate = int(text.intermediate_size)
        if use_double_wide and shared:
            intermediate *= 2

        layers.append(
            LayerSpec(
                index=index,
                attention_type=attention_type,
                hidden_size=int(text.hidden_size),
                query_heads=int(text.num_attention_heads),
                kv_heads=int(layer_config.num_key_value_heads),
                head_dim=int(layer_config.head_dim),
                intermediate_size=intermediate,
                has_kv_projections=not shared,
            )
        )

    return ModelArchitecture(
        model=model,
        revision=revision,
        sliding_window=int(text.sliding_window),
        layers=tuple(layers),
    )


def marker_dict(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def token_count_from_marker(marker: dict[str, Any]) -> int:
    """Read vLLM's flattened token dimension from a top-level input marker."""
    for key in MODEL_FORWARD_KEYS:
        shapes = marker.get(key)
        if isinstance(shapes, list) and shapes and isinstance(shapes[0], list):
            shape = shapes[0]
            if shape and isinstance(shape[0], int):
                return int(shape[0])
    raise ValueError(f"top-level model marker contains no input token shape: {marker}")


def load_trace(
    sqlite_path: Path,
    prompt_tokens: int,
    global_layers: frozenset[int] = sweep.GLOBAL_LAYERS,
) -> RequestTrace:
    """Split one captured request into top-level model passes."""
    with sqlite3.connect(sqlite_path) as connection:
        kernel_rows = connection.execute(
            """
            SELECT strings.value, kernel.start, kernel.end,
                   runtime.start, runtime.globalTid
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
            JOIN StringIds AS strings ON strings.id = kernel.demangledName
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
              ON runtime.correlationId = kernel.correlationId
             AND (runtime.globalTid & -16777216) = kernel.globalPid
            ORDER BY kernel.start
            """
        ).fetchall()
        nvtx_rows = connection.execute(
            """
            SELECT events.start, events.end, events.globalTid,
                   COALESCE(events.text, strings.value)
            FROM NVTX_EVENTS AS events
            LEFT JOIN StringIds AS strings ON strings.id = events.textId
            WHERE events.end IS NOT NULL
            ORDER BY events.start
            """
        ).fetchall()

    ranges_by_thread: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    forward_candidates: list[tuple[int, int, int, str, dict[str, Any]]] = []
    for start, end, global_tid, text in nvtx_rows:
        if global_tid is None:
            continue
        marker = marker_dict(text)
        module = marker.get("Module") if marker else None
        if module:
            ranges_by_thread[int(global_tid)].append(
                (int(start), int(end), str(module))
            )
        if marker and module and any(key in marker for key in MODEL_FORWARD_KEYS):
            forward_candidates.append(
                (int(start), int(end), int(global_tid), str(module), marker)
            )

    if not forward_candidates:
        raise RuntimeError(f"no top-level model input ranges found in {sqlite_path}")

    # Nested modules can also accept input_ids in other model families.  The
    # shortest module path is the outer model whose range contains all launches.
    minimum_depth = min(module.count(".") for _, _, _, module, _ in forward_candidates)
    forward_ranges = [
        ForwardRange(start, end, tid, token_count_from_marker(marker))
        for start, end, tid, module, marker in forward_candidates
        if module.count(".") == minimum_depth
    ]
    forward_ranges.sort(key=lambda item: item.start_ns)

    passes: list[PassMetrics] = []
    history = 0
    for index, model_range in enumerate(forward_ranges, start=1):
        passes.append(
            PassMetrics(
                prompt_tokens=prompt_tokens,
                pass_index=index,
                chunk_tokens=model_range.chunk_tokens,
                history_tokens=history,
                category_ns={category: 0 for category in sweep.ALL_CATEGORIES},
                category_kernel_counts={
                    category: 0 for category in sweep.ALL_CATEGORIES
                },
            )
        )
        history += model_range.chunk_tokens

    if history != prompt_tokens:
        raise RuntimeError(
            f"model-pass token shapes sum to {history}, expected {prompt_tokens}; "
            "Version 1 expects one captured request with one generated token"
        )

    unassigned_ns = {category: 0 for category in sweep.ALL_CATEGORIES}
    for name, kernel_start, kernel_end, launch_start, global_tid in kernel_rows:
        launch_start = int(launch_start)
        global_tid = int(global_tid)
        enclosing = {
            module
            for start, end, module in ranges_by_thread.get(global_tid, [])
            if start <= launch_start <= end
        }
        modules = tuple(sorted(enclosing, key=lambda item: (item.count("."), item)))
        category, _ = sweep.classify_kernel(str(name), modules, global_layers)
        duration = int(kernel_end) - int(kernel_start)

        matching = [
            index
            for index, model_range in enumerate(forward_ranges)
            if model_range.global_tid == global_tid
            and model_range.start_ns <= launch_start <= model_range.end_ns
        ]
        if len(matching) > 1:
            raise RuntimeError(f"kernel launch belongs to multiple model passes: {name}")
        if not matching:
            unassigned_ns[category] += duration
            continue

        metrics = passes[matching[0]]
        metrics.category_ns[category] += duration
        metrics.category_kernel_counts[category] += 1
        if metrics.gpu_start_ns is None or int(kernel_start) < metrics.gpu_start_ns:
            metrics.gpu_start_ns = int(kernel_start)
        if metrics.gpu_end_ns is None or int(kernel_end) > metrics.gpu_end_ns:
            metrics.gpu_end_ns = int(kernel_end)

    # A missing modeled kernel means our pass boundary did not contain all of
    # the launches.  Quietly treating that as request overhead would corrupt
    # the rate calibration.
    for category in sweep.ALL_CATEGORIES[:-1]:
        if unassigned_ns[category]:
            raise RuntimeError(
                f"{category} has kernels outside model-forward ranges in {sqlite_path}"
            )

    return RequestTrace(
        prompt_tokens=prompt_tokens,
        passes=tuple(passes),
        unassigned_ns=unassigned_ns,
    )


def rate_row(trace: RequestTrace, metrics: PassMetrics, work: PassWork) -> dict[str, Any]:
    projection_ms = metrics.category_ms("Attention projection GEMMs")
    mlp_ms = metrics.category_ms("MLP GEMMs")
    sliding_ms = metrics.category_ms("Sliding attention")
    global_ms = metrics.category_ms("Global attention")
    other_ms = metrics.category_ms("Other")
    return {
        "prompt_tokens": trace.prompt_tokens,
        "pass_index": metrics.pass_index,
        "chunk_tokens": metrics.chunk_tokens,
        "history_tokens": metrics.history_tokens,
        "projection_tflop": work.projection_flops / 1e12,
        "projection_ms": projection_ms,
        "projection_tflops_per_s": flops_to_tflops(work.projection_flops, projection_ms),
        "mlp_tflop": work.mlp_flops / 1e12,
        "mlp_ms": mlp_ms,
        "mlp_tflops_per_s": flops_to_tflops(work.mlp_flops, mlp_ms),
        "global_pairs_per_layer": work.global_pairs_per_layer,
        "global_attention_tflop": work.global_attention_flops / 1e12,
        "global_attention_ms": global_ms,
        "global_attention_tflops_per_s": flops_to_tflops(
            work.global_attention_flops,
            global_ms,
        ),
        "sliding_pairs_per_layer": work.sliding_pairs_per_layer,
        "sliding_attention_tflop": work.sliding_attention_flops / 1e12,
        "sliding_attention_ms": sliding_ms,
        "sliding_attention_tflops_per_s": flops_to_tflops(
            work.sliding_attention_flops,
            sliding_ms,
        ),
        "other_model_ms": other_ms,
        "model_kernel_ms": metrics.total_kernel_ms,
        "gpu_span_ms": metrics.gpu_span_ms,
        "kernel_count": sum(metrics.category_kernel_counts.values()),
    }


def curve_from_rows(rows: Iterable[dict[str, Any]], field: str) -> Curve:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["chunk_tokens"])].append(float(row[field]))
    points = tuple(
        (tokens, statistics.mean(values))
        for tokens, values in sorted(grouped.items())
    )
    return Curve(points)


def calibrate_model(
    architecture: ModelArchitecture,
    token_budget: int,
    traces: list[RequestTrace],
    rows: list[dict[str, Any]],
) -> EffectiveRateModel:
    calibration_prompts = {
        trace.prompt_tokens
        for trace in traces
        if len(trace.passes) == 1
        and trace.passes[0].history_tokens == 0
        and trace.prompt_tokens <= token_budget
    }
    calibration_rows = [
        row for row in rows if row["prompt_tokens"] in calibration_prompts
    ]
    if not calibration_rows:
        raise RuntimeError("no single-pass calibration cases were found")

    overheads = [
        trace.unassigned_ms
        for trace in traces
        if trace.prompt_tokens in calibration_prompts
    ]
    return EffectiveRateModel(
        architecture=architecture,
        token_budget=token_budget,
        projection_tflops=curve_from_rows(
            calibration_rows,
            "projection_tflops_per_s",
        ),
        mlp_tflops=curve_from_rows(calibration_rows, "mlp_tflops_per_s"),
        global_attention_tflops=curve_from_rows(
            calibration_rows,
            "global_attention_tflops_per_s",
        ),
        sliding_attention_tflops=curve_from_rows(
            calibration_rows,
            "sliding_attention_tflops_per_s",
        ),
        other_model_ms=curve_from_rows(calibration_rows, "other_model_ms"),
        request_overhead_ms=statistics.median(overheads),
    )


def percent_error(predicted: float, measured: float) -> float:
    return 100.0 * (predicted - measured) / measured


def prediction_rows(
    model: EffectiveRateModel,
    traces: list[RequestTrace],
    cases_by_length: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trace in sorted(traces, key=lambda item: item.prompt_tokens):
        prediction = model.predict_request(trace.prompt_tokens)
        case = cases_by_length[trace.prompt_tokens]
        measured = case["category_ms_per_request"]
        predicted = prediction["category_ms"]
        measured_total = float(case["total_kernel_ms_per_request"])
        predicted_total = float(prediction["total_kernel_ms"])
        split = "calibration" if len(trace.passes) == 1 else "holdout"
        row: dict[str, Any] = {
            "prompt_tokens": trace.prompt_tokens,
            "split": split,
            "pass_count": len(trace.passes),
        }
        names = {
            "projection": "Attention projection GEMMs",
            "mlp": "MLP GEMMs",
            "sliding_attention": "Sliding attention",
            "global_attention": "Global attention",
            "other": "Other",
        }
        for prefix, category in names.items():
            row[f"measured_{prefix}_ms"] = float(measured[category])
            row[f"predicted_{prefix}_ms"] = float(predicted[category])
            row[f"{prefix}_error_percent"] = percent_error(
                float(predicted[category]),
                float(measured[category]),
            )
        row.update(
            {
                "measured_total_kernel_ms": measured_total,
                "predicted_total_kernel_ms": predicted_total,
                "total_error_percent": percent_error(predicted_total, measured_total),
                "measured_server_ttft_ms": statistics.mean(
                    float(request["server_ttft_ms"])
                    for request in case["measured_requests"]
                ),
            }
        )
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def architecture_summary(architecture: ModelArchitecture) -> dict[str, Any]:
    one_token = architecture.work_for_pass(1, 0)
    shared_layers = sum(not layer.has_kv_projections for layer in architecture.layers)
    return {
        "model": architecture.model,
        "revision": architecture.revision,
        "num_layers": len(architecture.layers),
        "global_layers": len(architecture.global_layers),
        "sliding_layers": len(architecture.sliding_layers),
        "sliding_window": architecture.sliding_window,
        "kv_shared_layers": shared_layers,
        "projection_flops_per_token": one_token.projection_flops,
        "mlp_flops_per_token": one_token.mlp_flops,
        "layers": [asdict(layer) for layer in architecture.layers],
    }


def curve_json(curve: Curve) -> list[dict[str, float | int]]:
    return [
        {"chunk_tokens": tokens, "value": value}
        for tokens, value in curve.points
    ]


def aggregate_history_rows(
    rows: list[dict[str, Any]],
    chunk_tokens: int,
) -> list[dict[str, float]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if int(row["chunk_tokens"]) == chunk_tokens:
            grouped[int(row["history_tokens"])].append(row)
    return [
        {
            "history_tokens": float(history),
            "global_attention_ms": statistics.mean(
                float(row["global_attention_ms"]) for row in group
            ),
            "global_attention_tflops_per_s": statistics.mean(
                float(row["global_attention_tflops_per_s"]) for row in group
            ),
            "sliding_attention_ms": statistics.mean(
                float(row["sliding_attention_ms"]) for row in group
            ),
        }
        for history, group in sorted(grouped.items())
    ]


def plot_model(
    model: EffectiveRateModel,
    pass_rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.axisbelow": True,
        }
    )

    # Effective rates reveal the utilization knee.  Calibration points contain
    # no history and are the only observations used to build these curves.
    rate_specs = (
        ("projection_tflops_per_s", "Projection GEMMs"),
        ("mlp_tflops_per_s", "MLP GEMMs"),
        ("global_attention_tflops_per_s", "Global Attention"),
        ("sliding_attention_tflops_per_s", "Sliding Attention"),
    )
    calibration = [
        row
        for row in pass_rows
        if row["prompt_tokens"] <= model.token_budget and row["pass_index"] == 1
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for axis, (field, title) in zip(axes.flat, rate_specs):
        x = [int(row["chunk_tokens"]) for row in calibration]
        y = [float(row[field]) for row in calibration]
        axis.plot(x, y, "o-", color="#2A6F97")
        axis.set_xscale("log", base=2)
        axis.set_title(title)
        axis.set_ylabel("Effective TFLOP/s")
        axis.set_xlabel("Chunk tokens M")
    fig.suptitle("Version 1 Effective-Rate Calibration", fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_dir / "effective_rates_vs_chunk_size.png")
    plt.close(fig)

    # With M fixed, only global attention should grow with history.  The right
    # panel checks whether FLOPs/time stays stable as that history grows.
    history_rows = aggregate_history_rows(pass_rows, model.token_budget)
    if history_rows:
        history = [row["history_tokens"] for row in history_rows]
        fig, (time_axis, rate_axis) = plt.subplots(1, 2, figsize=(11, 4.8))
        time_axis.plot(
            history,
            [row["global_attention_ms"] for row in history_rows],
            "o-",
            color=sweep.CATEGORY_COLORS["Global attention"],
            label="Global attention",
        )
        time_axis.plot(
            history,
            [row["sliding_attention_ms"] for row in history_rows],
            "s-",
            color=sweep.CATEGORY_COLORS["Sliding attention"],
            label="Sliding attention",
        )
        time_axis.set_xlabel("History tokens S")
        time_axis.set_ylabel("Summed kernel time (ms)")
        time_axis.set_title(f"Fixed Current Chunk M = {model.token_budget:,}")
        time_axis.legend(frameon=False)

        rate_axis.plot(
            history,
            [row["global_attention_tflops_per_s"] for row in history_rows],
            "o-",
            color="#7F2717",
        )
        rate_axis.set_xlabel("History tokens S")
        rate_axis.set_ylabel("Effective TFLOP/s")
        rate_axis.set_title("Global-Attention Effective Rate")
        fig.suptitle("Attention History Scaling by Model Pass", fontweight="bold")
        fig.tight_layout()
        fig.savefig(plot_dir / "attention_time_and_rate_vs_history.png")
        plt.close(fig)

    lengths = [int(row["prompt_tokens"]) for row in predictions]
    measured = [float(row["measured_total_kernel_ms"]) for row in predictions]
    predicted = [float(row["predicted_total_kernel_ms"]) for row in predictions]
    fig, axis = plt.subplots(figsize=(9.5, 5.6))
    axis.plot(lengths, measured, "o-", color="#263238", label="Measured")
    axis.plot(lengths, predicted, "s--", color="#D1495B", label="Version 1 prediction")
    axis.axvline(
        model.token_budget,
        color="#666666",
        linestyle=":",
        label="Calibration boundary",
    )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Summed CUDA kernel time (ms)")
    axis.set_title("Measured vs. Predicted Prefill GPU Time")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plot_dir / "measured_vs_predicted_kernel_time.png")
    plt.close(fig)


def format_tokens(value: int | float) -> str:
    value = int(value)
    return f"{value // 1024}K" if value >= 1024 and value % 1024 == 0 else f"{value:,}"


def write_analysis(
    path: Path,
    model: EffectiveRateModel,
    pass_rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> None:
    holdouts = [row for row in predictions if row["split"] == "holdout"]
    history_rows = aggregate_history_rows(pass_rows, model.token_budget)
    holdout_names = ", ".join(
        format_tokens(row["prompt_tokens"]) for row in holdouts
    )
    if len(holdouts) == 1:
        holdout_description = f"The {holdout_names} request is held out"
    else:
        holdout_description = f"The {holdout_names} requests are held out"
    lines = [
        "# Prefill Performance Model V1",
        "",
        "## Scope",
        "",
        "Version 1 predicts **summed CUDA kernel duration** for an isolated prefill",
        "request. It is calibrated from single-pass prompts and evaluates longer",
        "prompts one vLLM model pass at a time. It does not predict queueing or",
        "production-mode TTFT; the traces use eager execution for NVTX attribution.",
        "",
        "Effective FLOP/s includes compute, memory traffic, cache behavior, masking,",
        "softmax, and fused work. No separate weight or KV-traffic term is added.",
        "",
        "## Architecture",
        "",
        f"- Decoder layers: {len(model.architecture.layers)}",
        f"- Global-attention layers: {len(model.architecture.global_layers)}",
        f"- Sliding-attention layers: {len(model.architecture.sliding_layers)}",
        f"- Sliding window: {model.architecture.sliding_window} tokens",
        f"- vLLM chunk budget: {model.token_budget:,} tokens",
        "",
        "## Calibration",
        "",
        "Only prompts at or below the token budget are used to calibrate the rate",
        f"curves. {holdout_description}, split into model",
        "passes, and predicted from their `(M, S)` shapes.",
        "",
        "| M | Projection TFLOP/s | MLP TFLOP/s | Global attention TFLOP/s | Sliding attention TFLOP/s |",
        "|---:|---:|---:|---:|---:|",
    ]
    curves = (
        model.projection_tflops,
        model.mlp_tflops,
        model.global_attention_tflops,
        model.sliding_attention_tflops,
    )
    for index, (tokens, _) in enumerate(model.projection_tflops.points):
        lines.append(
            f"| {format_tokens(tokens)} | "
            + " | ".join(f"{curve.points[index][1]:.2f}" for curve in curves)
            + " |"
        )

    lines.extend(
        [
            "",
            "## History Check",
            "",
            f"These rows hold the current chunk at M={model.token_budget:,} and vary",
            "the previously cached history. They are measurements, not fitted values.",
            "",
            "| M | S | Global attention ms | Effective global TFLOP/s | Sliding attention ms |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in history_rows:
        lines.append(
            f"| {format_tokens(model.token_budget)} | "
            f"{format_tokens(row['history_tokens'])} | "
            f"{row['global_attention_ms']:.2f} | "
            f"{row['global_attention_tflops_per_s']:.2f} | "
            f"{row['sliding_attention_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Holdout Predictions",
            "",
            "| Prompt | Passes | Measured kernel ms | Predicted kernel ms | Error | Global-attention error |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in holdouts:
        lines.append(
            f"| {format_tokens(row['prompt_tokens'])} | {row['pass_count']} | "
            f"{row['measured_total_kernel_ms']:.2f} | "
            f"{row['predicted_total_kernel_ms']:.2f} | "
            f"{row['total_error_percent']:+.2f}% | "
            f"{row['global_attention_error_percent']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- [`passes.csv`](passes.csv): one measured row per model pass, including FLOPs and effective rates.",
            "- [`predictions.csv`](predictions.csv): measured and predicted request-level category times.",
            "- [`model.json`](model.json): architecture, calibration curves, predictions, and assumptions.",
            "- [`plots/effective_rates_vs_chunk_size.png`](plots/effective_rates_vs_chunk_size.png)",
            "- [`plots/attention_time_and_rate_vs_history.png`](plots/attention_time_and_rate_vs_history.png)",
            "- [`plots/measured_vs_predicted_kernel_time.png`](plots/measured_vs_predicted_kernel_time.png)",
            "",
            "## Limits",
            "",
            "- Rates are specific to this GPU, dtype, vLLM/attention backend, and profiling mode.",
            "- History-rate transfer is validated only for full 16K chunks. Small tail chunks with long history require additional measurements.",
            "- Effective rates fold memory traffic into kernel time and therefore should not be combined with a separate byte/bandwidth term.",
            "- Concurrent serving requires a scheduler-step model because GEMMs can combine tokens from multiple requests.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.expanduser().resolve()
    results_path = experiment_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not results.get("complete"):
        raise RuntimeError(f"experiment is not complete: {results_path}")
    if int(results["settings"]["measured_requests"]) != 1:
        raise ValueError("Version 1 expects exactly one measured request per capture")

    token_budget = int(results["settings"]["token_budget"])
    architecture = load_architecture(results["model"], results["revision"])
    global_layers = frozenset(layer.index for layer in architecture.global_layers)
    traces: list[RequestTrace] = []
    cases_by_length: dict[int, dict[str, Any]] = {}

    print("Extracting model passes from saved Nsight traces...")
    for case in sorted(results["cases"], key=lambda item: item["prompt_tokens"]):
        prompt_tokens = int(case["prompt_tokens"])
        sqlite_path = Path(case["artifacts"]["nsys_sqlite"])
        if not sqlite_path.exists():
            sqlite_path = experiment_dir / f"prompt-{prompt_tokens:06d}" / "capture.sqlite"
        trace = load_trace(sqlite_path, prompt_tokens, global_layers)

        # Ensure the new per-pass accounting reconciles with the original
        # request-wide summary before using it for model calibration.
        reconstructed = {
            category: sum(metrics.category_ms(category) for metrics in trace.passes)
            + trace.unassigned_ns[category] / 1_000_000.0
            for category in sweep.ALL_CATEGORIES
        }
        for category in sweep.ALL_CATEGORIES:
            expected = float(case["category_ms_per_request"][category])
            if not math.isclose(reconstructed[category], expected, abs_tol=1e-6):
                raise RuntimeError(
                    f"per-pass {category} total {reconstructed[category]} does not "
                    f"match request summary {expected} for L={prompt_tokens}"
                )

        traces.append(trace)
        cases_by_length[prompt_tokens] = case

    pass_rows: list[dict[str, Any]] = []
    for trace in traces:
        for metrics in trace.passes:
            work = architecture.work_for_pass(
                metrics.chunk_tokens,
                metrics.history_tokens,
            )
            pass_rows.append(rate_row(trace, metrics, work))

    model = calibrate_model(architecture, token_budget, traces, pass_rows)
    predictions = prediction_rows(model, traces, cases_by_length)

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else experiment_dir / "performance_model_v1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "passes.csv", pass_rows)
    write_csv(output_dir / "predictions.csv", predictions)
    plot_model(model, pass_rows, predictions, output_dir)
    write_analysis(output_dir / "analysis.md", model, pass_rows, predictions)

    extra_predictions = [
        model.predict_request(length) for length in sorted(set(args.predict_lengths))
    ]
    holdouts = [row for row in predictions if row["split"] == "holdout"]
    manifest = {
        "schema_version": 1,
        "description": "Chunk-aware effective-rate prefill model",
        "source_experiment": str(experiment_dir),
        "scope": "summed CUDA kernel duration for one isolated prefill request",
        "architecture": architecture_summary(architecture),
        "token_budget": token_budget,
        "calibration": {
            "policy": "single-pass prompts only",
            "projection_tflops": curve_json(model.projection_tflops),
            "mlp_tflops": curve_json(model.mlp_tflops),
            "global_attention_tflops": curve_json(model.global_attention_tflops),
            "sliding_attention_tflops": curve_json(model.sliding_attention_tflops),
            "other_model_ms": curve_json(model.other_model_ms),
            "request_overhead_ms": model.request_overhead_ms,
        },
        "holdout_summary": [
            {
                "prompt_tokens": row["prompt_tokens"],
                "measured_total_kernel_ms": row["measured_total_kernel_ms"],
                "predicted_total_kernel_ms": row["predicted_total_kernel_ms"],
                "total_error_percent": row["total_error_percent"],
                "global_attention_error_percent": row[
                    "global_attention_error_percent"
                ],
            }
            for row in holdouts
        ],
        "additional_predictions": extra_predictions,
        "assumptions": [
            "Effective rates include compute, memory traffic, and fused work.",
            "The global-attention rate is indexed by M and assumed transferable across S.",
            "The sliding-attention rate is indexed by M.",
            "Rates outside the measured M interval are clamped.",
            "Request overhead is the median unassigned GPU kernel time from calibration requests.",
            "Queueing, CPU gaps, and production CUDA-graph behavior are outside Version 1.",
        ],
    }
    (output_dir / "model.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Version 1 model: {output_dir}")
    for row in holdouts:
        print(
            f"  L={row['prompt_tokens']:>6}: measured "
            f"{row['measured_total_kernel_ms']:.2f} ms, predicted "
            f"{row['predicted_total_kernel_ms']:.2f} ms "
            f"({row['total_error_percent']:+.2f}%)"
        )


if __name__ == "__main__":
    main()
