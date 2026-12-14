#!/usr/bin/env python3
"""Capture total GPU kernel duration for the existing TTFT workload.

This is a total-only measurement: it does not enable layerwise tracing or
assign individual kernels to model categories. Each capture surrounds one
request, and its SQLite export is kept for inspection.
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from run_prefill_sweep import (
    MODEL_ID, MODEL_REVISION, ProfiledServer, export_sqlite, make_prompt,
    send_request,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-budget", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[30000, 45000, 60000])
    parser.add_argument("--compilation-config", help="Explicit vLLM compilation configuration as JSON")
    parser.add_argument("--graph-nodes", action="store_true", help="Trace individual CUDA graph nodes")
    args = parser.parse_args()
    if args.token_budget < 1:
        parser.error("token budget must be positive")

    # These settings match the unprofiled TTFT sweep. A new server is needed
    # for each budget because vLLM fixes the scheduler budget at startup.
    args.host = "127.0.0.1"
    args.model = MODEL_ID
    args.revision = MODEL_REVISION
    args.startup_timeout = 900
    args.request_timeout = 900
    args.output_dir.mkdir(parents=True, exist_ok=False)
    prompt, prompt_metadata = make_prompt(max(args.prompt_lengths), args)
    result = {"model": args.model, "revision": args.revision,
              "token_budget": args.token_budget, "prompt": prompt_metadata,
              "complete": False, "cases": []}
    result_path = args.output_dir / "results.json"

    # Reuse the existing Nsight session and server lifecycle. Disable vLLM's
    # layerwise NVTX hooks to match the TTFT run and avoid tracing hundreds of
    # thousands of nested ranges at the smallest token budgets.
    server = ProfiledServer(args, args.output_dir)
    server.server_command.remove("--enable-layerwise-nvtx-tracing")
    server.launch_command.remove("--enable-layerwise-nvtx-tracing")
    if args.compilation_config:
        json.loads(args.compilation_config)
        server.server_command.remove("--enforce-eager")
        server.server_command.extend(["--compilation-config", args.compilation_config])
        prefix = server.launch_command[:server.launch_command.index("--show-output=true") + 1]
        if args.graph_nodes:
            prefix.append("--cuda-graph-trace=node")
        server.launch_command = prefix + server.server_command
    try:
        with server:
            for length in args.prompt_lengths:
                tokens = prompt[:length]
                endpoint = f"{server.base_url}/v1/completions"
                for i in range(3):
                    send_request(endpoint, tokens, f"warm-{length}-{i}", args.request_timeout)
                case_dir = args.output_dir / f"prompt-{length}"
                case_dir.mkdir()
                time.sleep(0.25)
                server.start_capture(case_dir / "capture")
                try:
                    # Allow the collection state to reach the engine process.
                    time.sleep(0.5)
                    request = send_request(endpoint, tokens, f"measured-{length}", args.request_timeout)
                finally:
                    server.stop_capture()
                report = case_dir / "capture.nsys-rep"
                database = export_sqlite(server.nsys, report)
                with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
                    count, duration_ns = connection.execute(
                        "SELECT COUNT(*), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL"
                    ).fetchone()
                if not count or duration_ns is None:
                    raise RuntimeError(f"No CUDA kernels found in {database}")
                case = {"prompt_tokens": length, "kernel_count": count,
                        "summed_kernel_ms": duration_ns / 1_000_000,
                        "profiled_request": request, "sqlite": str(database)}
                result["cases"].append(case)
                result_path.write_text(json.dumps(result, indent=2) + "\n")
                print(f"Budget {args.token_budget}, prompt {length}: "
                      f"{case['summed_kernel_ms']:.3f} ms summed kernels "
                      f"({count} kernels)", flush=True)
        result["complete"] = True
    finally:
        result_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
