#!/usr/bin/env python3
"""Capture one cached decode wave with Nsight Systems.

The eager, compiled and graph views are for understanding execution, not
latency benchmarking. All requests in a wave share the same warm prefix.
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp

from run_decode_model import request
from run_prefill_sweep import (
    MODEL_ID, MODEL_REVISION, ProfiledServer, export_sqlite, make_prompt,
    require_gpu_metrics,
)


async def send_wave(endpoint, tokens, output_tokens, concurrency, name):
    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        return await asyncio.gather(*[
            request(session, endpoint, tokens, output_tokens, f"{name}-{i}")
            for i in range(concurrency)
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=["eager", "compiled", "graph"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpu-metrics", action="store_true",
                        help="Sample GPU hardware metrics (requires counter access)")
    parser.add_argument("--no-split-kv", action="store_true",
                        help="Use the experiment plugin to force Triton's 2D attention path")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=20)
    parser.add_argument("--model-limit", type=int, help="Match another experiment's max model length")
    parser.add_argument("--no-layerwise", action="store_true", help="Disable layerwise NVTX instrumentation")
    args = parser.parse_args()
    if min(args.context, args.concurrency, args.output_tokens) < 1:
        parser.error("context, concurrency and output tokens must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.host, args.model, args.revision = "127.0.0.1", MODEL_ID, MODEL_REVISION
    if args.model_limit is not None and args.model_limit < args.context + args.output_tokens:
        parser.error("model limit must include the prompt and generated tokens")
    args.prompt_lengths = [(args.model_limit - 1) if args.model_limit else args.context + args.output_tokens]
    args.token_budget = 8192
    args.gpu_memory_utilization = 0.85
    args.startup_timeout = 900
    args.request_timeout = 900
    tokens, prompt_metadata = make_prompt(args.context, args)
    server = ProfiledServer(args, args.output_dir)
    if args.no_split_kv:
        # The entry point is discovered through this experiment-only path.
        # It changes no installed vLLM files and only affects this server.
        plugin_path = str(Path(__file__).resolve().parent / "triton_2d_plugin")
        server.environment_overrides["PYTHONPATH"] = os.pathsep.join(
            [plugin_path, os.environ.get("PYTHONPATH", "")]
        )
        if "VLLM_PLUGINS" in os.environ:
            server.environment_overrides["VLLM_PLUGINS"] = (
                os.environ["VLLM_PLUGINS"] + ",force_triton_2d"
            ).strip(",")

    # Reuse the established profiler lifecycle, while matching the cached
    # decode experiment's server name, scheduler, and prefix-cache settings.
    command = server.server_command
    command[command.index("--max-num-seqs") + 1] = str(args.concurrency)
    command[command.index("--served-model-name") + 1] = "gemma-decode"
    command[command.index("--no-enable-prefix-caching")] = "--enable-prefix-caching"
    command.remove("--no-async-scheduling")
    command.append("--enable-prompt-tokens-details")
    if args.view == "graph":
        command.remove("--enforce-eager")
        command.remove("--enable-layerwise-nvtx-tracing")
    elif args.view == "compiled":
        # Match eager instrumentation, but allow vLLM compilation without graphs.
        command.remove("--enforce-eager")
        command.extend(["--compilation-config", '{"mode":3,"cudagraph_mode":"NONE"}'])
    if args.no_layerwise and "--enable-layerwise-nvtx-tracing" in command:
        command.remove("--enable-layerwise-nvtx-tracing")
    # ProfiledServer builds the launch command during initialization, so
    # update its application arguments after changing the server command.
    prefix = server.launch_command[:server.launch_command.index("--show-output=true") + 1]
    if args.view == "graph":
        prefix.append("--cuda-graph-trace=node")
    server.launch_command = prefix + command
    result = {"view": args.view, "context": args.context, "concurrency": args.concurrency,
              "gpu_metrics": args.gpu_metrics, "no_split_kv": args.no_split_kv,
              "output_tokens": args.output_tokens, "prompt": prompt_metadata,
              "server_command": command, "nsys_command": server.launch_command,
              "complete": False}
    result_path = args.output_dir / "results.json"
    try:
        with server:
            endpoint = f"{server.base_url}/v1/completions"
            # Prime the prefix and CUDA/kernel shapes before recording.
            asyncio.run(send_wave(endpoint, tokens, 1, 1, "prime"))
            warm = asyncio.run(send_wave(endpoint, tokens, args.output_tokens, args.concurrency, "warm"))
            time.sleep(0.25)
            server.start_capture(args.output_dir / "capture")
            try:
                time.sleep(0.5)
                measured = asyncio.run(send_wave(endpoint, tokens, args.output_tokens, args.concurrency, "measured"))
            finally:
                server.stop_capture()
            for item in measured:
                if (item["prompt_tokens"] != args.context or item["completion_tokens"] != args.output_tokens
                        or item["cached_tokens"] is None or item["cached_tokens"] < args.context - 64):
                    raise RuntimeError(f"Unexpected request or cache state: {item}")
            report = args.output_dir / "capture.nsys-rep"
            if not report.exists():
                raise RuntimeError(f"Missing report: {report}")
            database = export_sqlite(server.nsys, report)
            if args.gpu_metrics:
                require_gpu_metrics(database)
            result.update({"warm_requests": warm, "measured_requests": measured,
                           "report": str(report), "sqlite": str(database), "complete": True})
    finally:
        result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {report}")


if __name__ == "__main__":
    main()
