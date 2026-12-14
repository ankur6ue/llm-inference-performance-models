# Cross-Model Prefill Prediction

- Source rates: `google/gemma-4-E2B-it` on the RTX 5090
- Target architecture: `google/gemma-4-E4B-it` at revision `ee0ef6023621cff504d758262d4e04895a5af4a2`
- Target decoder: 42 layers (7 global, 35 sliding)
- vLLM prefill token budget: 16,384
- Output metric: summed CUDA kernel duration for one isolated request

## Architecture Work

| Quantity | Source E2B | Target E4B | Ratio |
|---|---:|---:|---:|
| Projection FLOP/token | 556,793,856 | 1,174,405,120 | 2.109x |
| MLP FLOP/token | 3,114,270,720 | 6,606,028,800 | 2.121x |
| Global-attention FLOP/pair | 114,688 | 114,688 | 1.000x |
| Sliding-attention FLOP/pair | 229,376 | 286,720 | 1.250x |

## Predictions

All times are milliseconds. `Other 1x` is the direct Version 1 transfer.
Larger multipliers are sensitivity checks, not confidence bounds.

| Prompt | Projection | MLP | Sliding attention | Global attention | Other 1x | Total, Other 1x | Total, Other 1.5x | Total, Other 2x |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 8.54 | 33.43 | 2.33 | 1.01 | 3.34 | 48.65 | 50.04 | 51.43 |
| 2K | 13.13 | 69.01 | 5.01 | 3.80 | 5.70 | 96.65 | 99.22 | 101.78 |
| 8K | 48.04 | 257.77 | 21.51 | 59.75 | 24.19 | 411.27 | 423.08 | 434.90 |
| 16K | 97.37 | 502.49 | 44.76 | 231.29 | 60.02 | 935.93 | 965.66 | 995.39 |
| 32K | 194.74 | 1004.99 | 90.23 | 925.12 | 119.48 | 2334.56 | 2394.02 | 2453.47 |

## Actual Validation

The error is `(predicted - measured) / measured`; positive values
mean Version 1 overpredicted. TTFT includes CPU gaps but queueing was
negligible in these concurrency-one requests.

| Prompt | Predicted kernel ms | Measured kernel ms | Error | Measured TTFT ms |
|---:|---:|---:|---:|---:|
| 1K | 48.65 | 48.30 | +0.72% | 57.14 |
| 2K | 96.65 | 93.99 | +2.83% | 102.64 |
| 8K | 411.27 | 416.34 | -1.22% | 421.15 |
| 16K | 935.93 | 947.97 | -1.27% | 953.01 |
| 32K | 2334.56 | 2277.33 | +2.51% | 2287.65 |

### Category Error

| Prompt | Projection | MLP | Sliding attention | Global attention | Other |
|---:|---:|---:|---:|---:|---:|
| 1K | +29.58% | +1.29% | -2.85% | -2.72% | -36.67% |
| 2K | +6.53% | +8.33% | -5.32% | +7.08% | -37.55% |
| 8K | +0.31% | +1.83% | -4.57% | +17.17% | -42.10% |
| 16K | +5.81% | +0.55% | -1.21% | +16.76% | -46.78% |
| 32K | +3.05% | +0.88% | +0.37% | +17.86% | -45.01% |

The small total error includes cancellation between categories;
global attention is overpredicted at long lengths while Other is
underpredicted.

## Interpretation

- Projection, MLP, and attention FLOPs use the target architecture.
- Effective TFLOP/s curves are reused unchanged from the E2B RTX 5090 sweep.
- Different E4B matrix shapes can change achieved GEMM throughput.
- E4B has two KV heads versus E2B's one; useful global-attention FLOPs match, but KV traffic does not.
- The direct estimate reuses E2B Other time; the sensitivity columns scale only that model work.
- Queueing, CPU gaps, and production CUDA-graph behavior remain outside Version 1.
