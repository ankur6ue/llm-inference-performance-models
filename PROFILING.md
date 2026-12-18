# Gemma E2B profiling scripts

Run these from the directory containing the scripts. An experiment directory
holds data, not copies of the scripts. Use a new directory for each capture;
the analysis commands can be repeated on existing reports.

| Task | Script | Input or output |
| --- | --- | --- |
| Fit ITL versus prompt length | [fit_itl.py](fit_itl.py) | Full decode JSON to two CSVs and three plots |
| Profile uncached prefill | [run_prefill_sweep.py](run_prefill_sweep.py) | Nsight Systems reports and SQLite exports |
| Profile cached decode | [profile_decode_views.py](profile_decode_views.py) | One Systems capture per view and concurrency |
| Profile individual attention launches | [profile_attention_ncu.py](profile_attention_ncu.py) | Workload launched under Nsight Compute |
| Summarize Systems | [summarize_systems.py](summarize_systems.py) | Seven captures to `systems.csv` and `attention_times.csv` |
| Summarize Compute | [summarize_compute.py](summarize_compute.py) | Three reports to `compute.csv` |
| Plot GPU metrics | [plot_metrics.py](plot_metrics.py) | Both summary tables and the two batch-1 SQLite traces |

## Decode ITL

Use the full default [decode sweep](run_decode_model.py), not the short
smoke test. The reference slides use 200 output tokens, initial lengths
1,024 / 8,192 / 32,768 / 65,536 and offered concurrency 1 / 2 / 4 / 8 / 16.

```bash
python fit_itl.py results/decode-full/results.json
```

Pass `--output-dir DIR` to write elsewhere. The fit uses linear axes and
reports signed errors and interior holdouts. It does not change the decode
predictor's interpolation on log2 axes.

## Split-KV experiment

This recipe reproduces a specific Gemma 4 E2B, RTX 5090, BF16, TP=1
experiment. It assumes vLLM 0.30.0's legacy runner and Triton backend,
35 layers in groups of four sliding and one global, and 16 KV segments.
The summaries check the expected kernel layout; they are not parsers for
arbitrary models. The plots use the reference hardware labels.

Install Nsight Systems (`nsys`) and Nsight Compute (`ncu`) on PATH. The
original tools were 2025.3.2 and 2025.3.1 respectively. Hardware counters
require profiling permissions. Check `nsys profile --gpu-metrics-devices=help`
before launching the model. Run the profilers separately on an idle GPU.

### Systems: times and sampled device activity

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export MAX_JOBS=4 NVCC_THREADS=1 FLASHINFER_NVCC_THREADS=1
out=results/gemma-gpu-metrics
python run_prefill_sweep.py --gpu 0 --gpu-metrics --prompt-lengths 8192 \
  --token-budget 8192 --skip-plots --output-dir "$out/prefill"

for b in 1 2 4; do
  python profile_decode_views.py --view graph --gpu 0 --gpu-metrics \
    --context 8192 --concurrency "$b" --output-tokens 20 --output-dir "$out/split-b$b"
  python profile_decode_views.py --view graph --gpu 0 --gpu-metrics --no-split-kv \
    --context 8192 --concurrency "$b" --output-tokens 20 --output-dir "$out/unsplit-b$b"
done
python summarize_systems.py "$out"
```

The 32 uncached suffix tokens produce the first output token. The summary
uses the remaining 19 graph replays, not the entire request. The 10 kHz
device samples can span several kernels. SMs Active is not peak FLOP/s.
For separate investigations use `--view eager` for layerwise NVTX or
`--view compiled` for compilation without graphs; neither is the graph view
required by this summary.

The unsplit control uses [force_triton_2d.py](triton_2d_plugin/force_triton_2d.py).
Its small `.dist-info` directory supplies the vLLM plugin entry point. Keep
it beside the module. Only the unsplit server gets that directory on its
Python path. No installed vLLM files change. The 2D and 3D kernels also
differ in tiling, so this is a comparison of backend paths.

### Compute: per-kernel counters

Continue with the same shell and output directory. The driver runs the
engine in-process, warms up outside the capture and uses the CUDA profiler
start/stop APIs. The Compute summary excludes each suffix pass, then checks
two decode steps per batch. Use Systems rather than Compute for timings.

```bash
export TORCHINDUCTOR_COMPILE_THREADS=2
metrics=sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.sum,sm__cycles_elapsed.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,launch__grid_size
for mode in prefill split unsplit; do
  ncu --target-processes application-only --profile-from-start off \
    --graph-profiling node --cache-control none --clock-control none \
    --kernel-name 'regex:kernel_unified_attention|reduce_segments' \
    --metrics "$metrics" --log-file "$out/ncu-$mode.log" --export "$out/ncu-$mode" \
    python profile_attention_ncu.py "$mode"
done
python summarize_compute.py "$out"
python plot_metrics.py "$out"
```

To rebuild from saved captures, set `out` to their directory and run just
the two summary commands and the plotter. No GPU or model load is needed;
the Compute summary uses `ncu --import`. The plotter writes
`gpu_activity.png`, `decode_timeline.png` and `attention_activity.png`
beside the CSVs. Raw reports, server logs and checkpoints stay local.
