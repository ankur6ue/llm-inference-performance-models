#!/usr/bin/env python3
"""Walk through one saved Nsight Systems SQLite capture.

Run from this directory, for example:

  python walk_through_profile.py results/20261017-gemma-4-e2b-prefill-length-sweep/prompt-000512

Set breakpoints in main() and inspect kernel_rows, nvtx_rows, enclosing,
and records. This reads existing files; it does not start vLLM or the GPU.
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from run_prefill_sweep import (
    ALL_CATEGORIES,
    GLOBAL_LAYERS,
    KernelRecord,
    classify_kernel,
    module_name,
    summarize_records,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="Prompt directory or capture.sqlite")
    parser.add_argument(
        "--global-layers", type=int, nargs="+", default=None,
        help="Zero-based global attention layer indices, if absent from results.json",
    )
    args = parser.parse_args()

    # Older E2B runs did not record the layer layout. Only use the known E2B
    # default for that model; an E4B run has a different layer pattern.
    sqlite_path = args.profile / "capture.sqlite" if args.profile.is_dir() else args.profile
    sqlite_path = sqlite_path.resolve()
    if not sqlite_path.is_file():
        parser.error(f"SQLite capture not found: {sqlite_path}")
    case_dir = sqlite_path.parent
    manifest_path = case_dir.parent / "results.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    global_layers = args.global_layers
    if global_layers is None:
        global_layers = manifest.get("settings", {}).get("global_attention_layers")
    if global_layers is None and manifest.get("model") == "google/gemma-4-E2B-it":
        global_layers = sorted(GLOBAL_LAYERS)
    if global_layers is None:
        parser.error("global layer indices not in results.json; supply --global-layers")
    global_layers = frozenset(global_layers)

    summary_path = case_dir / "summary.json"
    saved_summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    measured_requests = len(saved_summary.get("measured_requests", []))
    if not measured_requests:
        measured_requests = manifest.get("settings", {}).get("measured_requests", 1)

    # Open read-only: sqlite3.connect(path) would create an empty database if
    # the path were wrong. Timestamps and durations in this export are in ns.
    with sqlite3.connect(sqlite_path.as_uri() + "?mode=ro", uri=True) as connection:
        # One row per matched GPU kernel. correlationId links the GPU activity
        # to its CPU CUDA runtime call. globalTid contains process + thread;
        # masking the low 24 thread bits matches the kernel's globalPid.
        kernel_rows = connection.execute(
            """
            SELECT kernel.rowid, strings.value, kernel.end - kernel.start,
                   runtime.start, runtime.globalTid
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
            JOIN StringIds AS strings ON strings.id = kernel.demangledName
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
              ON runtime.correlationId = kernel.correlationId
             AND (runtime.globalTid & -16777216) = kernel.globalPid
            ORDER BY kernel.start
            """
        ).fetchall()
        # NVTX ranges describe CPU-side module calls. Text may be inline or
        # interned in StringIds, so COALESCE chooses whichever is present.
        nvtx_rows = connection.execute(
            """
            SELECT events.start, events.end, events.globalTid,
                   COALESCE(events.text, strings.value)
            FROM NVTX_EVENTS AS events
            LEFT JOIN StringIds AS strings ON strings.id = events.textId
            WHERE events.end IS NOT NULL
            """
        ).fetchall()
        all_kernel_count = connection.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()[0]

    # Keep only NVTX text containing a vLLM module name. A thread can have
    # nested ranges, e.g. model -> layer -> attention -> qkv_proj.
    ranges_by_thread = defaultdict(list)
    for start, end, thread_id, text in nvtx_rows:
        module = module_name(text)
        if module is not None and thread_id is not None:
            ranges_by_thread[int(thread_id)].append((int(start), int(end), module))

    records = []
    examples = {}
    for row_id, name, duration_ns, launch_ns, thread_id in kernel_rows:
        # Use the CPU launch time, not the GPU start time: CUDA launches are
        # asynchronous and execution can begin after the NVTX range ends.
        enclosing = {
            module for start, end, module in ranges_by_thread.get(int(thread_id), [])
            if start <= int(launch_ns) <= end
        }
        modules = tuple(sorted(enclosing, key=lambda item: (item.count("."), item)))
        category, layer = classify_kernel(name, modules, global_layers)
        records.append(KernelRecord(name, int(duration_ns), modules, category, layer))
        # Keep one example per category for an easy end-to-end inspection.
        examples.setdefault(category, (row_id, name, duration_ns, launch_ns, thread_id, modules))

    # Like the sweep, sum GPU kernel durations and divide by request count.
    # This is not elapsed wall time: GPU idle gaps are absent, and concurrent
    # kernels could make the sum exceed the elapsed interval.
    result = summarize_records(records, measured_requests)
    print(f"SQLite: {sqlite_path}")
    print(f"Model: {manifest.get('model', 'unknown')}; global layers: {sorted(global_layers)}")
    print(f"GPU kernel rows: {all_kernel_count}; rows after runtime join: {len(kernel_rows)}")
    print(f"Closed NVTX ranges: {len(nvtx_rows)}; measured requests: {measured_requests}")
    if len(kernel_rows) != all_kernel_count:
        print("WARNING: join count differs from GPU row count; inspect unmatched or duplicate joins.")
    print("\nCategory                         Count  GPU ms/request  Saved ms/request")
    for category in ALL_CATEGORIES:
        saved = saved_summary.get("category_ms_per_request", {}).get(category)
        saved_text = f"{saved:10.6f}" if saved is not None else "       n/a"
        print(f"{category:30} {result['category_kernel_counts'][category]:6d} "
              f"{result['category_ms_per_request'][category]:15.6f} {saved_text}")
    print(f"Total: {result['total_kernel_ms_per_request']:.6f} ms/request")
    print(f"Attention kernels with no layer: {result['attention_kernels_without_layer']}")

    print("\nOne kernel per category (module paths are outer to inner):")
    for category in ALL_CATEGORIES:
        if category not in examples:
            continue
        row_id, name, duration_ns, launch_ns, thread_id, modules = examples[category]
        print(f"\n{category}: kernel row {row_id}, GPU {duration_ns / 1000:.3f} us")
        print(f"  CPU launch: {launch_ns} ns, thread: {thread_id}")
        print(f"  kernel: {name}")
        for module in modules:
            print(f"  module: {module}")


if __name__ == "__main__":
    main()
