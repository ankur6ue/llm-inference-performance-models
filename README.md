# LLM Inference Performance Models

Small, measurement-driven models for exploring **prefill** and **decode**
performance. The reference experiments use Google Gemma 4 E2B, a single
NVIDIA RTX 5090, and vLLM. The code and data are intended for learning and
experimentation, not as universal performance predictions.

## Script guide

| Goal | Start here |
| --- | --- |
| Cache the model or check a single generation | [download_model.py](download_model.py), [run_trial.py](run_trial.py) |
| Measure and model prefill | [run_prefill_sweep.py](run_prefill_sweep.py), [analyze_prefill_model.py](analyze_prefill_model.py), [predict_prefill_transfer.py](predict_prefill_transfer.py) |
| Compare TTFT and GPU time | [run_small_prompt_ttft.py](run_small_prompt_ttft.py), [run_kernel_time_sweep.py](run_kernel_time_sweep.py) |
| Measure, predict and plot decode ITL | [run_decode_model.py](run_decode_model.py), [fit_itl.py](fit_itl.py) |
| Inspect an Nsight trace | [walk_through_profile.py](walk_through_profile.py) |
| Compare split and unsplit attention | [profile_decode_views.py](profile_decode_views.py), [profile_attention_ncu.py](profile_attention_ncu.py) |
| Analyze and plot hardware counters | [summarize_systems.py](summarize_systems.py), [summarize_compute.py](summarize_compute.py), [plot_metrics.py](plot_metrics.py) |

See [PROFILING.md](PROFILING.md) for the Nsight Systems and Compute commands,
expected capture layout, and how to regenerate the CSVs and plots.

## What is predicted?

| Model | Prediction | Important distinction |
| --- | --- | --- |
| Prefill | Sum of CUDA kernel durations for an isolated request | Not elapsed GPU time or time to first token (TTFT). Kernel overlap, host gaps, queueing, and serving overhead can make these differ. |
| Decode | Median of per-request mean inter-token latencies (ITL) for a cached-prefix workload | Not TTFT, streaming ITL, a per-token percentile, or a direct measurement of scheduled GPU batch size. |

Separate scripts measure TTFT and summed kernel time so those quantities can
be compared. Do not assume their difference is solely launch overhead: the
runs may also differ in profiling, compilation, CUDA graphs, and scheduling.

## How the models work

### Prefill

An Nsight Systems sweep captures CUDA kernels and vLLM layerwise NVTX ranges.
The analysis connects each GPU kernel to a CPU launch via the CUDA correlation
ID and then associates the CPU launch with the enclosing NVTX module. The
kernel durations are summed across layers in four categories: attention
projection GEMMs, MLP GEMMs, sliding attention, and global attention. A fifth
`Other` category captures the remaining kernels.

For each single-pass calibration prompt, the model divides architecture-based
useful FLOPs by the corresponding category's summed kernel time to get an
effective rate. Rates are interpolated against the current chunk size. For a
new request, it splits the prompt into chunks and sums the predicted time for
each pass, including the attention work against its history. It also estimates
`Other` work and once-per-request kernel overhead.

These effective rates include the observed effects of memory movement,
masking, softmax, and kernel implementation; do not add a separate memory-time
term to them. The bundled calibration uses zero-history, single-pass prompts
from 128 through 16,384 tokens. Rates outside that range are clamped to the
nearest measured endpoint. Applying a zero-history rate to a pass with history,
especially a small tail chunk with long history, is an approximation. Rates
are hardware-, architecture-, dtype-, backend-, and execution-mode-dependent.

The bundled prefill traces used eager execution with NVTX layer tracing. They
do not directly predict graph-enabled production TTFT or concurrent serving.
Transferring E2B rates to E4B is an experiment: different matrix shapes, KV
traffic, and kernels may change actual rates. The `Other` sensitivity values
are scenarios, not statistical confidence intervals.

### Decode

The runner warms a shared cached prefix and measures non-streaming request
waves over a grid of initial context lengths and offered concurrencies. It
stores vLLM's mean ITL for each request and takes the median across requests.
The predictor interpolates grid values on log2 context and concurrency axes;
it refuses to extrapolate beyond the measured grid.

Offered concurrency need not equal the active decode batch size. Each request's
history grows during generation, and shared-prefix cache behavior may differ
from independent production histories. The measured workload, generated length,
GPU, backend, and execution configuration are part of the model.

## Requirements

- Linux, Python 3.12, a suitable NVIDIA GPU and driver, and sufficient GPU and
  host memory for the model and requested context. The reference GPU is an RTX
  5090; memory requirements and usable lengths vary across devices.
- A compatible CUDA/vLLM/PyTorch installation. [requirements.txt](requirements.txt)
  records the original Python package versions; it is not a guarantee that
  compatible wheels are available for every OS, GPU, or CUDA setup. Follow the
  relevant vLLM installation instructions for your platform.
- NVIDIA Nsight Systems (`nsys` on `PATH`) for collecting new prefill kernel
  traces. Predictions from saved calibration data do not need Nsight or a GPU.
- Access to the gated Gemma models on Hugging Face, acceptance of the model
  terms, and local Hugging Face authentication. The prefill prediction needs the
  target model's configuration; running experiments also downloads its weights.
  Do not commit authentication tokens or downloaded model files.

With a compatible Python/CUDA environment already available:

```bash
python -m pip install -r requirements.txt
```

The reference runner limits JIT compilation to `MAX_JOBS=4` and one NVCC
thread per job to reduce host-memory pressure. Compilation, GPU memory use,
and trace sizes can still be substantial. Long-context runs should be made on
an otherwise idle GPU; start with the smoke tests below.

## Use the saved models

Run from the repository root. These prediction commands do not start vLLM or
load weights. The prefill command downloads or reads a cached target config.

```bash
# Apply the E2B/RTX 5090 prefill calibration to the pinned Gemma 4 E4B config.
python predict_prefill_transfer.py \
  --prompt-lengths 1024 8192 16384 32768

# Change the modeled scheduler budget; the final chunk may be smaller.
python predict_prefill_transfer.py \
  --token-budget 8192 --prompt-lengths 32768 33565

# Estimate the reference decode workload at an in-grid context/concurrency.
python run_decode_model.py predict calibration/e2b-rtx5090-decode.json \
  --context 16384 --concurrency 4

# Recreate the three decode ITL plots and two fit tables without a GPU.
python fit_itl.py calibration/e2b-rtx5090-decode.json --output-dir results/itl-fit
```

Prefill reports are written to `results/predictions/` by default; use
`--output-prefix` to keep separate reports. Use `--target-model` and
`--target-revision` together to select another supported Gemma 4 architecture.
The bundled prefill manifest's budget defaults to 16,384 tokens. Changing the
budget changes the modeled chunk schedule, not the calibration dataset.

## Collect a new calibration

The scripts launch temporary local vLLM servers and download model assets if
needed. Their output directories must not already exist. Results under
`results/` are ignored by Git because raw traces and logs can be very large.

```bash
# Optional: download the pinned checkpoint and test one text-only request.
python download_model.py
python run_trial.py --gpu 0 --enforce-eager

# Short prefill smoke sweep, then analyze the resulting SQLite exports.
python run_prefill_sweep.py --gpu 0 --prompt-lengths 128 512 1024 \
  --token-budget 1024 --output-dir results/prefill-smoke
python analyze_prefill_model.py results/prefill-smoke

# A new full default sweep and its model.
python run_prefill_sweep.py --gpu 0 --output-dir results/prefill-full
python analyze_prefill_model.py results/prefill-full
python predict_prefill_transfer.py \
  --model-manifest results/prefill-full/performance_model_v1/model.json

# Small functional decode test. This is not the reference 200-token workload.
python run_decode_model.py run --gpu 0 --eager \
  --contexts 1024 2048 --concurrency 1 2 --output-tokens 16 \
  --repeats 1 --output-dir results/decode-smoke
python run_decode_model.py predict results/decode-smoke/results.json \
  --context 1536 --concurrency 1

# Full default decode grid: contexts 1K, 8K, 32K, 64K; offered concurrency
# 1, 2, 4, 8, 16; 200 generated tokens; three measured waves.
python run_decode_model.py run --gpu 0 --output-dir results/decode-full
```

The decode runner verifies cached-token counts, allowing a small uncached
suffix by default. The smoke run uses eager mode; the full default run uses the
legacy vLLM runner and its normal compiled/graph configuration. See `--help`
for timeouts, ports, memory utilization, compilation options, and other settings.

## Measuring TTFT and inspecting traces

```bash
# Unprofiled server-side TTFT; omit --graph to use eager execution.
python run_small_prompt_ttft.py --gpu 0 --graph --token-budget 4096 \
  --prompt-lengths 128 512 1024 --repeats 5 --output-dir results/ttft-smoke

# Separate run to sum GPU kernel durations, including non-model kernels.
python run_kernel_time_sweep.py --gpu 0 --token-budget 4096 \
  --prompt-lengths 1024 --output-dir results/kernel-smoke

# Step through kernel-to-NVTX attribution for a newly captured prefill case.
python walk_through_profile.py results/prefill-smoke/prompt-000512
```

Each profiled case contains an Nsight report, a SQLite export, classified
kernel data, and request metrics. Inspect `.nsys-rep` in the Nsight GUI, or
step through `walk_through_profile.py` to see how the SQLite tables are joined.
The sample scripts are designed for the reference Gemma/vLLM setup; a different
backend may require updates to the kernel classification rules.

## Reference data

- [Prefill calibration](calibration/e2b-rtx5090-prefill.json) and
  [per-pass/prediction tables and plots](results-reference/prefill/).
  On the original eager-mode E2B sweep, 32K and 64K requests were held out of
  calibration; predicted summed-kernel errors were -0.99% and +0.05%,
  respectively. These are two points, not a general accuracy guarantee.
- The [E4B transfer validation](results-reference/prefill/e4b-transfer-validation.md)
  compares predictions with a separate sweep. The close total errors partly
  reflect cancellation between category errors.
- [Decode measurements](calibration/e2b-rtx5090-decode.json) and
  [grid, interpolation check, and plot](results-reference/decode/).
- The prefill calibration and decode grid are from **different experiments**
  and execution configurations. Local executable paths were removed from
  metadata; the numerical measurements are unchanged. Original raw Nsight
  captures are not included, so independently rebuilding the saved prefill
  manifest from those exact captures requires obtaining them or collecting a
  fresh sweep. The included CSVs are derived data, not raw traces.

## Tests

```bash
python -m unittest discover -v
```

The unit tests exercise calculation, classification, and interpolation without
starting vLLM or using a GPU. They do not replace end-to-end GPU validation.
