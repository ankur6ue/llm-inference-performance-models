#!/usr/bin/env python3
"""Run one deterministic, non-streaming Gemma 4 E2B text-generation trial."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any


MODEL_ID = "google/gemma-4-E2B-it"
MODEL_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
DEFAULT_PROMPT = (
    "Explain in four concise bullet points why increasing batch size can improve "
    "GPU utilization during transformer inference."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu", default="0", help="Physical GPU index")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Skip CUDA graph capture for a faster, lower-risk smoke startup",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1")
    if args.max_model_len < args.max_tokens + 1:
        raise ValueError("--max-model-len must leave room for the generated tokens")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("--gpu-memory-utilization must be between 0 and 1")


def gpu_details(physical_gpu_index: str) -> dict[str, str]:
    """Capture enough GPU metadata to make the trial result self-describing."""
    command = [
        "nvidia-smi",
        f"--id={physical_gpu_index}",
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True).strip()
    name, compute_capability, memory_mib, driver = [
        part.strip() for part in output.split(",")
    ]
    return {
        "physical_index": physical_gpu_index,
        "name": name,
        "compute_capability": compute_capability,
        "memory_mib": memory_mib,
        "driver_version": driver,
    }


def optional_metric(metrics: object | None, name: str) -> Any:
    """Return a JSON-friendly vLLM metric without depending on private APIs."""
    value = getattr(metrics, name, None)
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    args = parse_args()
    validate_args(args)

    # vLLM initializes CUDA while it is imported. Select the physical GPU first
    # so a mixed 5090/5080 system cannot choose a device implicitly.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # FlashInfer may JIT-compile a kernel on its first use. Make the build tool
    # beside this Python interpreter discoverable even when the virtualenv was
    # not activated, and keep compilation within the workstation's RAM budget.
    venv_bin = str(Path(sys.executable).parent)
    os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("FLASHINFER_NVCC_THREADS", "1")
    os.environ.setdefault("NVCC_THREADS", "1")

    from vllm import LLM, SamplingParams

    print(f"Loading {args.model}@{args.revision} on physical GPU {args.gpu}...")
    load_started = time.perf_counter()
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        disable_log_stats=False,
        seed=0,
    )
    load_seconds = time.perf_counter() - load_started

    # Greedy decoding makes the smoke output repeatable and avoids conflating a
    # runtime check with sampling variability.
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=0,
    )
    messages = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": args.prompt},
    ]

    generation_started = time.perf_counter()
    request = llm.chat(
        messages,
        sampling_params=sampling_params,
        use_tqdm=False,
        chat_template_kwargs={"enable_thinking": False},
    )[0]
    generation_seconds = time.perf_counter() - generation_started

    completion = request.outputs[0]
    prompt_tokens = len(request.prompt_token_ids or [])
    output_tokens = len(completion.token_ids)
    metrics = request.metrics
    first_token_latency = optional_metric(metrics, "first_token_latency")

    result = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": args.model,
        "revision": args.revision,
        "mode": "text-only",
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "enforce_eager": args.enforce_eager,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "gpu": gpu_details(args.gpu),
        "software": {
            name: version(name)
            for name in ("torch", "transformers", "vllm", "huggingface-hub")
        },
        "timing": {
            "model_load_seconds": load_seconds,
            "generation_wall_seconds": generation_seconds,
            "first_token_latency_seconds": first_token_latency,
        },
        "tokens": {
            "prompt": prompt_tokens,
            "generated": output_tokens,
            "finish_reason": completion.finish_reason,
            "num_preemptions": optional_metric(metrics, "num_preemptions"),
        },
        "prompt": args.prompt,
        "response": completion.text.strip(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / f"trial_{datetime.now():%Y%m%d-%H%M%S}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Model load:       {load_seconds:.2f} s")
    print(f"Generation wall:  {generation_seconds:.2f} s")
    print(f"Tokens:           {prompt_tokens} prompt + {output_tokens} generated")
    if isinstance(first_token_latency, (int, float)):
        print(f"First-token time: {first_token_latency:.3f} s")
    print(f"Result:           {result_path}")
    print("\nResponse:\n")
    print(completion.text.strip())


if __name__ == "__main__":
    main()
