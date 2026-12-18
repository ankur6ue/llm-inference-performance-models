"""Summarize the per-kernel counter captures made by profile_attention_ncu.py."""

import argparse
import ast
import csv
import io
import subprocess
from collections import defaultdict
from pathlib import Path


def read_kernels(report):
    # ncu exports one row per (launch ID, metric). Group these by launch ID.
    data = subprocess.check_output([
        "ncu", "--import", report, "--csv", "--page", "details",
        "--print-metric-name", "name", "--print-units", "base",
    ], text=True)
    kernels = {}
    for row in csv.DictReader(io.StringIO(data)):
        k = kernels.setdefault(int(row["ID"]), {})
        k["name"] = row["Kernel Name"]
        k["grid"] = ast.literal_eval(row["Grid Size"])
        k[row["Metric Name"]] = float(row["Metric Value"])
    return [kernels[i] for i in sorted(kernels)]


def groups(root, mode):
    # The suffix is a separate 2D attention pass before each pair of
    # decode steps. Its 32 queries per request give a much larger X grid.
    launches = iter(read_kernels(root / f"ncu-{mode}.ncu-rep"))
    prefill = mode == "prefill"
    for batch in ([1] if prefill else [1, 2, 4]):
        if not prefill:
            for _ in range(35):
                suffix = next(launches)
                assert suffix["name"] == "kernel_unified_attention"
                assert suffix["grid"] == (17 * batch, 1, 1)

        # One query block per sequence plus the backend's extra padding.
        x = 4097 if prefill else batch + batch // 2
        z = 16 if mode == "split" else 1
        by_layer = defaultdict(list)
        for _ in range(1 if prefill else 2):
            for i in range(35):
                layer = "global" if i % 5 == 4 else "sliding"
                main = next(launches)
                assert main["name"] == "kernel_unified_attention"
                assert main["grid"] == (x, 1, z)
                by_layer[layer, "main"].append(main)
                if mode == "split":
                    reduction = next(launches)
                    assert reduction["name"] == "reduce_segments"
                    assert reduction["grid"] == (batch, 8, 1)
                    by_layer[layer, "reduce"].append(reduction)

        for (layer, op), kernels in by_layer.items():
            # Weight longer launches by their actual elapsed SM cycles.
            active = sum(k["sm__cycles_active.sum"] for k in kernels)
            elapsed = sum(k["sm__cycles_elapsed.sum"] for k in kernels)
            yield {
                "mode": mode, "batch": batch, "layer": layer, "kernel": op,
                "launches": len(kernels), "grid": kernels[0]["grid"],
                "SMs Active %": round(100 * active / elapsed, 4),
                "active_SM_cycles": int(active), "elapsed_SM_cycles": int(elapsed),
            }
    assert next(launches, None) is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path,
                        help="Directory containing the prefill, split and unsplit .ncu-rep files")
    root = parser.parse_args().experiment_dir
    rows = [row for mode in ["prefill", "split", "unsplit"] for row in groups(root, mode)]
    with (root / "compute.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
