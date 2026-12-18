"""Rebuild the two Nsight Systems tables for the 8K split-KV experiment."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

METRICS = ["SMs Active", "Tensor Active", "SM Issue", "DRAM Read Bandwidth"]


def sample_windows(db, windows):
    # The device is sampled at 10 kHz. Use only timestamps inside the model
    # passes, never the long idle periods before and after the request.
    rows = db.execute("""
        SELECT timestamp, metricName, value
        FROM GPU_METRICS JOIN TARGET_INFO_GPU_METRICS USING (typeId, metricId)
        WHERE timestamp BETWEEN ? AND ? AND metricName LIKE '%[Throughput %]'
        ORDER BY timestamp
    """, (windows[0][0], windows[-1][1]))
    samples = defaultdict(dict)
    for t, name, value in rows:
        metric = name.split(" [")[0]
        if metric in METRICS:
            samples[t][metric] = value

    # Verify uniform spacing before using a simple sample mean. Check the
    # gaps between replays too, although we exclude those from the main mean.
    times = list(samples)
    if len(times) < 2:
        raise ValueError("No usable GPU metrics in the model windows; check the capture")
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert times[0] - windows[0][0] < 110_000
    assert windows[-1][1] - times[-1] < 110_000
    assert min(gaps) > 90_000 and max(gaps) < 110_000
    active = [row for t, row in samples.items() if any(a <= t <= b for a, b in windows)]
    summary = {"samples": len(active), "max_gap_us": max(gaps) / 1000}
    for name in METRICS:
        summary[name + " %"] = round(mean(row[name] for row in active), 3)
    summary["SMs Active incl. gaps %"] = round(mean(row["SMs Active"] for row in samples.values()), 3)
    return summary


def summarize(folder, mode, batch):
    prefill = mode == "prefill"
    if not prefill:
        result = json.loads((folder / "results.json").read_text())
        requests = result["measured_requests"]
        assert len(requests) == batch and result["complete"]
        assert all(r["cached_tokens"] == 8160 and r["completion_tokens"] == 20 for r in requests)

    # In these graph captures every replay has one CUDA correlation ID.
    # The suffix uses no graph, so it drops out of the decode windows.
    passes = defaultdict(list)
    database = (folder / "capture.sqlite").resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        for k in db.execute("""
            SELECT start, end, correlationId, graphNodeId, gridX, gridY, gridZ, s.value AS name
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            ORDER BY start
        """):
            if prefill:
                passes[0].append(k)
            elif k["graphNodeId"] is not None:
                passes[k["correlationId"]].append(k)
        assert len(passes) == (1 if prefill else 19)
        windows = [(ks[0]["start"], ks[-1]["end"]) for ks in passes.values()]
        counters = sample_windows(db, windows)

    # Verify the 35 graph positions repeat. Use Gemma's layer order, not a
    # duration threshold, to classify attention: S S S S G, repeated 7 times.
    times = defaultdict(int)
    node_order = None
    for kernels in passes.values():
        attn = [k for k in kernels if k["name"] == "kernel_unified_attention"]
        reduce = [k for k in kernels if k["name"] == "reduce_segments"]
        assert len(attn) == 35 and len(reduce) == (35 if mode == "split" else 0)
        assert all(k["gridZ"] == (16 if mode == "split" else 1) for k in attn)
        assert all(k["gridX"] == batch and k["gridY"] == 8 for k in reduce)
        order = [k["graphNodeId"] for k in attn + reduce]
        if not prefill:
            assert len(set(order)) == len(order)
            assert node_order is None or order == node_order
            node_order = order
        for op, launches in [("main", attn), ("reduce", reduce)]:
            for i, k in enumerate(launches):
                layer = "global" if i % 5 == 4 else "sliding"
                times[layer, op] += k["end"] - k["start"]

    # Report elapsed graph time separately from summed attention durations.
    row = {"mode": mode, "batch": batch, "passes": len(passes)}
    row["span_ms_per_pass"] = round(mean(b - a for a, b in windows) / 1e6, 5)
    row["ITL_ms"] = "" if prefill else round(mean(r["mean_itl_ms"] for r in requests), 5)
    row.update(counters)
    timing = {"mode": mode, "batch": batch}
    for layer in ["sliding", "global"]:
        for op in ["main", "reduce"]:
            timing[f"{layer}_{op}_ms"] = round(times[layer, op] / len(passes) / 1e6, 6)
    timing["attention_ms"] = round(sum(times.values()) / len(passes) / 1e6, 6)
    return row, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path,
                        help="Directory containing prefill/, split-b1/, unsplit-b1/, etc.")
    root = parser.parse_args().experiment_dir
    results = [summarize(root / "prefill/prompt-008192", "prefill", 1)]
    for batch in [1, 2, 4]:
        for mode in ["split", "unsplit"]:
            results.append(summarize(root / f"{mode}-b{batch}", mode, batch))

    for name, rows in zip(["systems.csv", "attention_times.csv"], zip(*results)):
        with (root / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
