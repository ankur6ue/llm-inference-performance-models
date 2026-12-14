#!/usr/bin/env python3
"""Measure unprofiled, single-request TTFT for small Gemma E2B prompts.

One warmed server handles every request. Each length is warmed separately,
then the measured lengths are shuffled in each round to reduce time-order bias.
The JSON retains every measurement, not just the summary.
"""

import argparse
import json
import os
import random
import shlex
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from run_prefill_sweep import (
    MODEL_ID, MODEL_REVISION, SERVED_MODEL_NAME, build_server_command,
    make_prompt, port_is_available, send_request, tail,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--graph", action="store_true", help="Enable vLLM compiled/CUDA-graph execution")
    parser.add_argument("--compilation-config", help="Explicit vLLM compilation configuration as JSON")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.token_budget < 1 or any(length < 1 for length in args.prompt_lengths):
        parser.error("token budget and prompt lengths must be positive")
    if not port_is_available("127.0.0.1", args.port):
        parser.error(f"port {args.port} is in use")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    lengths = args.prompt_lengths
    # Reuse the existing server settings without NVTX instrumentation. The
    # legacy runner stays fixed in both eager and graph comparisons.
    args.host = "127.0.0.1"
    args.model = MODEL_ID
    args.revision = MODEL_REVISION
    args.prompt_lengths = lengths
    command = build_server_command(args)
    command.remove("--enable-layerwise-nvtx-tracing")
    if args.compilation_config:
        json.loads(args.compilation_config)
        command.remove("--enforce-eager")
        command.extend(["--compilation-config", args.compilation_config])
    elif args.graph:
        command.remove("--enforce-eager")
    prompt, prompt_metadata = make_prompt(max(lengths), args)
    endpoint = f"http://127.0.0.1:{args.port}/v1/completions"
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": args.gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "VLLM_USE_V2_MODEL_RUNNER": "0", "MAX_JOBS": "4",
                        "NVCC_THREADS": "1", "FLASHINFER_NVCC_THREADS": "1"})
    environment["PATH"] = str(Path(command[0]).parent) + os.pathsep + environment.get("PATH", "")
    result = {
        "started_at": datetime.now().astimezone().isoformat(),
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "server_command": command, "gpu": args.gpu, "prompt": prompt_metadata,
        "warmups_per_length": 3, "rounds": args.repeats, "random_seed": 42,
        "note": "Unprofiled legacy runner; GPU sharing should be recorded separately.",
        "graph_enabled": args.graph if not args.compilation_config else None,
        "compilation_config": json.loads(args.compilation_config) if args.compilation_config else None,
        "measurements": [],
    }
    print("Starting: " + shlex.join(command), flush=True)
    with (args.output_dir / "server.log").open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  env=environment, start_new_session=True)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited: {tail(args.output_dir / 'server.log')}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2):
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise TimeoutError("vLLM server did not become ready")

            for length in lengths:
                for index in range(3):
                    send_request(endpoint, prompt[:length], f"warm-{length}-{index}", 120)
                print(f"Warmed {length} tokens", flush=True)
            rng = random.Random(42)
            for round_index in range(args.repeats):
                order = lengths.copy()
                rng.shuffle(order)
                for length in order:
                    sample = send_request(endpoint, prompt[:length],
                                          f"r{round_index}-l{length}", 120)
                    sample["round"] = round_index
                    result["measurements"].append(sample)
                print(f"Completed round {round_index + 1}/{args.repeats}", flush=True)
            result["summary"] = {}
            for length in lengths:
                samples = [s for s in result["measurements"] if s["prompt_tokens"] == length]
                ttft = [s["server_ttft_ms"] for s in samples]
                if any(value is None for value in ttft):
                    raise RuntimeError("Server did not provide TTFT metrics")
                result["summary"][str(length)] = {
                    "n": len(ttft), "median_ttft_ms": statistics.median(ttft),
                    "min_ttft_ms": min(ttft), "max_ttft_ms": max(ttft),
                    "median_e2e_ms": statistics.median(s["client_e2e_ms"] for s in samples),
                    "median_queue_ms": statistics.median(s["server_queue_ms"] for s in samples),
                }
            result["complete"] = True
        finally:
            # Only stop the process group this script started.
            import signal
            os.killpg(server.pid, signal.SIGTERM) if server.poll() is None else None
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
            result["finished_at"] = datetime.now().astimezone().isoformat()
            (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    for length, summary in result["summary"].items():
        print(f"{length:>5} tokens: {summary['median_ttft_ms']:.3f} ms median TTFT")


if __name__ == "__main__":
    main()
