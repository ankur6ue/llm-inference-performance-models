#!/usr/bin/env python3
"""Measure and interpolate cached-prefix decode latency for Gemma E2B.

`run` starts a temporary vLLM server and measures non-streaming request waves.
`predict` interpolates a saved grid without starting vLLM or using the GPU.
Concurrency is an offered workload, not a measured GPU batch size.
"""

import argparse
import asyncio
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

from run_prefill_sweep import MODEL_ID, MODEL_REVISION, make_prompt, port_is_available, tail


def bracket(points, value):
    """Find neighboring grid values; refuse unsupported extrapolation."""
    points = sorted(points)
    if not points or value < points[0] or value > points[-1]:
        raise ValueError(f"{value} outside measured range {points}")
    for low, high in zip(points, points[1:]):
        if low <= value <= high:
            fraction = (math.log2(value) - math.log2(low)) / (math.log2(high) - math.log2(low))
            return low, high, fraction
    return points[0], points[0], 0.0


def predict(cases, concurrency, context):
    """Bilinear interpolation of median request-mean ITL on log2 axes."""
    table = {(c["concurrency"], c["context_tokens"]): c["median_mean_itl_ms"] for c in cases}
    b0, b1, fb = bracket({b for b, _ in table}, concurrency)
    s0, s1, fs = bracket({s for _, s in table}, context)
    try:
        v00, v01 = table[b0, s0], table[b0, s1]
        v10, v11 = table[b1, s0], table[b1, s1]
    except KeyError as exc:
        raise ValueError(f"Incomplete grid: missing {exc}") from exc
    low = v00 + fs * (v01 - v00)
    high = v10 + fs * (v11 - v10)
    return low + fb * (high - low)


async def request(session, url, prompt, output_tokens, name):
    payload = {"model": "gemma-decode", "prompt": prompt, "max_tokens": output_tokens,
               "temperature": 0, "ignore_eos": True, "add_special_tokens": False,
               "request_id": name, "seed": 0}
    start = time.perf_counter()
    async with session.post(url, json=payload) as response:
        body = await response.json()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {body}")
    usage = body.get("usage") or {}
    metrics = body.get("metrics") or {}
    return {"request_id": name, "client_ms": (time.perf_counter() - start) * 1000,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "mean_itl_ms": metrics.get("mean_itl_ms"),
            "ttft_ms": metrics.get("time_to_first_token_ms"),
            "queue_ms": metrics.get("queue_time_ms")}


async def collect(args, prompt, results, path):
    url = f"http://127.0.0.1:{args.port}/v1/completions"
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for length in args.contexts:
            tokens = prompt[:length]
            # A completed request populates the cache before any measured wave.
            await request(session, url, tokens, 1, f"prime-{length}")
            for concurrency in args.concurrency:
                async def wave(label):
                    start = time.perf_counter()
                    requests = await asyncio.gather(*[
                        request(session, url, tokens, args.output_tokens, f"{label}-{i}")
                        for i in range(concurrency)
                    ])
                    return requests, time.perf_counter() - start

                # Warm the matching request and batch shapes before measuring.
                await wave(f"warm-{length}-{concurrency}")
                observations = []
                durations = []
                for repetition in range(args.repeats):
                    requests, duration = await wave(f"m-{length}-{concurrency}-{repetition}")
                    for item in requests:
                        if item["prompt_tokens"] != length or item["completion_tokens"] != args.output_tokens:
                            raise RuntimeError(f"Unexpected token count: {item}")
                        # APC can leave a small uncached suffix due to block
                        # and hybrid-cache alignment. Record the actual count.
                        if item["cached_tokens"] is None or item["cached_tokens"] < length - args.cache_tolerance:
                            raise RuntimeError(f"Prefix cache hit missing or too small: {item}")
                        if item["mean_itl_ms"] is None:
                            raise RuntimeError(f"Server did not return mean ITL: {item}")
                    observations.extend(requests)
                    durations.append(duration)
                case = {"context_tokens": length, "concurrency": concurrency,
                        "median_mean_itl_ms": statistics.median(r["mean_itl_ms"] for r in observations),
                        "min_mean_itl_ms": min(r["mean_itl_ms"] for r in observations),
                        "max_mean_itl_ms": max(r["mean_itl_ms"] for r in observations),
                        "median_wave_output_tokens_per_s": statistics.median(
                            concurrency * args.output_tokens / t for t in durations),
                        "wave_seconds": durations, "requests": observations}
                results["cases"].append(case)
                path.write_text(json.dumps(results, indent=2) + "\n")
                print(f"context={length} offered={concurrency}: "
                      f"median request-mean ITL {case['median_mean_itl_ms']:.3f} ms", flush=True)


def run(args):
    if not port_is_available("127.0.0.1", args.port):
        raise RuntimeError(f"Port {args.port} is already in use")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # make_prompt needs model/revision and returns one deterministic sequence;
    # every request in this first experiment deliberately shares its prefix.
    args.model, args.revision = MODEL_ID, MODEL_REVISION
    prompt, metadata = make_prompt(max(args.contexts), args)
    vllm = Path(sys.executable).with_name("vllm")
    command = [str(vllm), "serve", MODEL_ID, "--revision", MODEL_REVISION,
               "--served-model-name", "gemma-decode", "--host", "127.0.0.1",
               "--port", str(args.port), "--tensor-parallel-size", "1", "--dtype", "bfloat16",
               "--max-model-len", str(max(8192, max(args.contexts) + args.output_tokens)),
               "--max-num-seqs", str(max(args.concurrency)), "--max-num-batched-tokens", "8192",
               "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--language-model-only",
               "--enable-prefix-caching", "--enable-prompt-tokens-details", "--enable-per-request-metrics",
               "--disable-uvicorn-access-log", "--uvicorn-log-level", "warning"]
    if args.eager:
        command.append("--enforce-eager")
    if args.compilation_config:
        command.extend(["--compilation-config", args.compilation_config])
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": args.gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "MAX_JOBS": "4", "NVCC_THREADS": "1", "FLASHINFER_NVCC_THREADS": "1",
                "VLLM_USE_V2_MODEL_RUNNER": "0"})
    env["PATH"] = str(vllm.parent) + os.pathsep + env.get("PATH", "")
    results = {"model": MODEL_ID, "revision": MODEL_REVISION, "created": datetime.now(timezone.utc).isoformat(),
               "command": command, "prompt": metadata, "prefix_mode": "shared",
               "output_tokens": args.output_tokens, "repeats": args.repeats,
               "eager": args.eager, "compilation_config": json.loads(args.compilation_config) if args.compilation_config else None,
               "runner": "legacy", "complete": False, "cases": []}
    path = args.output_dir / "results.json"
    print("Starting vLLM:", " ".join(command), flush=True)
    with (args.output_dir / "server.log").open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited: {tail(args.output_dir / 'server.log')}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2):
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise TimeoutError("vLLM startup timed out")
            asyncio.run(collect(args, prompt, results, path))
            results["complete"] = True
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
            path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect_parser = sub.add_parser("run")
    collect_parser.add_argument("--output-dir", type=Path, required=True)
    collect_parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 8192, 32768, 65536])
    collect_parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    collect_parser.add_argument("--output-tokens", type=int, default=200)
    collect_parser.add_argument("--repeats", type=int, default=3)
    collect_parser.add_argument("--cache-tolerance", type=int, default=64)
    collect_parser.add_argument("--gpu", default="0")
    collect_parser.add_argument("--port", type=int, default=8012)
    collect_parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    collect_parser.add_argument("--startup-timeout", type=int, default=900)
    collect_parser.add_argument("--request-timeout", type=int, default=900)
    collect_parser.add_argument("--eager", action="store_true")
    collect_parser.add_argument("--compilation-config", help="Explicit vLLM compilation configuration as JSON")
    predict_parser = sub.add_parser("predict")
    predict_parser.add_argument("results", type=Path)
    predict_parser.add_argument("--context", type=int, required=True)
    predict_parser.add_argument("--concurrency", type=int, required=True)
    args = parser.parse_args()
    if args.action == "predict":
        data = json.loads(args.results.read_text())
        if not data.get("complete"):
            parser.error("results are incomplete")
        print(f"Predicted median request-mean ITL: {predict(data['cases'], args.concurrency, args.context):.3f} ms")
        print("Offered concurrency is not measured active decode batch size.")
    else:
        if args.eager and args.compilation_config:
            parser.error("--eager cannot be combined with --compilation-config")
        if args.compilation_config:
            json.loads(args.compilation_config)
        if (min(args.contexts + args.concurrency) < 1 or args.output_tokens < 2 or args.repeats < 1 or args.cache_tolerance < 0
                or len(set(args.contexts)) != len(args.contexts)
                or len(set(args.concurrency)) != len(args.concurrency)):
            parser.error("contexts/concurrency must be unique positive values; output tokens >= 2; repeats >= 1")
        run(args)


if __name__ == "__main__":
    main()
