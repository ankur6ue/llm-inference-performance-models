#!/usr/bin/env python3
"""Profile Gemma 4 prefill while sweeping the prompt length.

The experiment keeps one vLLM server alive and performs one warm request before
profiling each prompt length.  Every measured request gets its own Nsight
Systems capture.  vLLM's layerwise NVTX ranges tell us which model module
launched each CUDA kernel, so we can separate:

* attention-projection GEMMs (QKV/Q and output projections),
* MLP GEMMs (gate/up and down projections),
* sliding-window attention,
* global attention, and
* all remaining kernels.

The profiler uses eager execution because vLLM's layerwise NVTX tracing is not
available through CUDA graphs.  These measurements are therefore intended to
explain scaling, not to replace production-mode latency measurements.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


MODEL_ID = "google/gemma-4-E2B-it"
MODEL_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
SERVED_MODEL_NAME = "gemma-4-e2b"

# Powers of two cover the long-context regime.  The extra points below 512
# make the sliding window's quadratic-to-linear transition visible.
DEFAULT_PROMPT_LENGTHS = (
    128,
    256,
    384,
    512,
    768,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
)

SLIDING_WINDOW = 512
GLOBAL_LAYERS = frozenset(range(4, 35, 5))
ALL_CATEGORIES = (
    "Attention projection GEMMs",
    "MLP GEMMs",
    "Sliding attention",
    "Global attention",
    "Other",
)
CATEGORY_COLORS = {
    "Attention projection GEMMs": "#2A9D8F",
    "MLP GEMMs": "#457B9D",
    "Sliding attention": "#E9C46A",
    "Global attention": "#E76F51",
    "Other": "#8D99AE",
}

# Gemma 4 uses vLLM's Triton unified-attention implementation on this machine.
# The additional names make the parser tolerant of a backend change.
ATTENTION_KERNEL_TERMS = (
    "kernel_unified_attention",
    "context_attention_fwd",
    "prefill_attention",
)
LAYER_PATTERN = re.compile(r"\.layers\.(\d+)(?:\.|$)")


@dataclass(frozen=True)
class KernelRecord:
    """One CUDA kernel and the model modules active when it was launched."""

    name: str
    duration_ns: int
    modules: tuple[str, ...]
    category: str
    layer: int | None


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0", help="Physical GPU index")
    parser.add_argument(
        "--gpu-metrics", action="store_true",
        help="Sample Nsight GPU hardware metrics (requires counter access)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument(
        "--prompt-lengths",
        type=int,
        nargs="+",
        default=list(DEFAULT_PROMPT_LENGTHS),
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=16384,
        help="vLLM max_num_batched_tokens; prompts above this are chunked",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--warmup-requests", type=int, default=1)
    parser.add_argument("--measured-requests", type=int, default=1)
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to results/<timestamp>-prefill-length-sweep",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Collect and classify traces without importing Matplotlib",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the server command without loading the model",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.prompt_lengths or any(length < 1 for length in args.prompt_lengths):
        raise ValueError("prompt lengths must be positive")
    if len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        raise ValueError("prompt lengths must not contain duplicates")
    if args.token_budget < 1:
        raise ValueError("--token-budget must be positive")
    if args.warmup_requests < 1 or args.measured_requests < 1:
        raise ValueError("warmup and measured request counts must be positive")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("--gpu-memory-utilization must be between 0 and 1")
    if not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")


def run_command(
    command: list[str],
    *,
    timeout_s: float = 300.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a control/export command and retain its diagnostics."""
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if check and completed.returncode != 0:
        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RuntimeError(
            f"command exited with code {completed.returncode}: "
            f"{shlex.join(command)}\n\n{output}"
        )
    return completed


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tail(path: Path, line_count: int = 80) -> str:
    if not path.exists():
        return "<log file does not exist>"
    return "\n".join(path.read_text(errors="replace").splitlines()[-line_count:])


def port_is_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True
    except OSError:
        return False


def vllm_executable() -> str:
    """Use the vLLM executable beside the Python running this script."""
    beside_python = Path(sys.executable).with_name("vllm")
    if beside_python.is_file():
        return str(beside_python)
    discovered = shutil.which("vllm")
    if discovered:
        return discovered
    raise FileNotFoundError("vllm was not found beside Python or on PATH")


def build_server_command(args: argparse.Namespace) -> list[str]:
    """Build the explicit vLLM command recorded in the experiment manifest."""
    # A short smoke sweep may still use the normal 16K scheduler budget.  Keep
    # the model limit at least that large so vLLM's budget-sized startup dummy
    # pass cannot exceed max_model_len.
    max_model_len = max(max(args.prompt_lengths) + 1, args.token_budget)
    return [
        vllm_executable(),
        "serve",
        args.model,
        "--revision",
        args.revision,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        str(args.token_budget),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--language-model-only",
        "--enforce-eager",
        "--enable-layerwise-nvtx-tracing",
        "--enable-per-request-metrics",
        "--disable-uvicorn-access-log",
        "--uvicorn-log-level",
        "warning",
    ]


class ProfiledServer:
    """Own one vLLM process tree inside an interactive Nsight session."""

    def __init__(self, args: argparse.Namespace, output_dir: Path) -> None:
        self.args = args
        self.output_dir = output_dir
        self.nsys = shutil.which("nsys")
        if not self.nsys:
            raise FileNotFoundError("nsys was not found on PATH")

        self.server_command = build_server_command(args)
        self.session_name = f"gemma-prefill-{os.getpid()}"
        self.launch_command = [
            self.nsys,
            "launch",
            f"--session-new={self.session_name}",
            "--trace=cuda,nvtx",
            "--cuda-event-trace=false",
            "--show-output=true",
            *self.server_command,
        ]
        self.log_path = output_dir / "server.log"
        self.control_log_path = output_dir / "nsys-control.log"
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self.capture_active = False
        self.environment_overrides: dict[str, str] = {}

    @property
    def base_url(self) -> str:
        return f"http://{self.args.host}:{self.args.port}"

    def _record_control(
        self,
        label: str,
        command: list[str],
        completed: subprocess.CompletedProcess[str],
    ) -> None:
        with self.control_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n## {label}\n$ {shlex.join(command)}\n")
            handle.write(completed.stdout or "")
            handle.write(completed.stderr or "")

    def start(self) -> None:
        if not port_is_available(self.args.host, self.args.port):
            raise RuntimeError(f"{self.args.host}:{self.args.port} is already in use")

        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = self.args.gpu
        environment.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        environment.setdefault("MAX_JOBS", "4")
        environment.setdefault("FLASHINFER_NVCC_THREADS", "1")
        environment.setdefault("NVCC_THREADS", "1")

        # vLLM 0.30 accepts --enable-layerwise-nvtx-tracing with its V2 model
        # runner, but that runner does not register the hooks.  The legacy
        # runner executes the same model modules and exposes the documented
        # layer ranges needed for attribution.
        environment["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        environment.update(self.environment_overrides)

        # Keep Ninja and the other virtual-environment tools visible to vLLM.
        venv_bin = str(Path(self.server_command[0]).parent)
        environment["PATH"] = venv_bin + os.pathsep + environment.get("PATH", "")

        self.log_handle = self.log_path.open("w", encoding="utf-8")
        print("Starting layer-traced vLLM server...", flush=True)
        self.process = subprocess.Popen(
            self.launch_command,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.args.startup_timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"profiled vLLM exited with code {self.process.returncode}\n\n"
                    f"Last server log lines:\n{tail(self.log_path)}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=2.0):
                    print("vLLM is ready.", flush=True)
                    return
            except (OSError, urllib.error.URLError):
                time.sleep(1.0)

        raise TimeoutError(
            f"vLLM did not become ready within {self.args.startup_timeout:.0f}s\n\n"
            f"Last server log lines:\n{tail(self.log_path)}"
        )

    def start_capture(self, output_base: Path) -> None:
        command = [
            self.nsys,
            "start",
            f"--session={self.session_name}",
            "--sample=none",
            "--cpuctxsw=none",
            "--backtrace=none",
            f"--output={output_base}",
            "--force-overwrite=true",
            "--stats=false",
        ]
        if getattr(self.args, "gpu_metrics", False):
            command.extend([
                f"--gpu-metrics-devices={self.args.gpu}",
                "--gpu-metrics-frequency=10000",
            ])
        completed = run_command(command)
        self._record_control("start capture", command, completed)
        self.capture_active = True

    def stop_capture(self) -> None:
        if not self.capture_active:
            return
        command = [self.nsys, "stop", f"--session={self.session_name}"]
        completed = run_command(command, timeout_s=900.0)
        self._record_control("stop capture", command, completed)
        self.capture_active = False

    def stop(self) -> None:
        if self.capture_active:
            try:
                self.stop_capture()
            except Exception:
                pass

        if self.process is not None and self.process.poll() is None:
            command = [
                self.nsys,
                "shutdown",
                f"--session={self.session_name}",
                "--kill=sigterm",
            ]
            completed = run_command(command, timeout_s=60.0, check=False)
            self._record_control("shutdown session", command, completed)
            try:
                self.process.wait(timeout=60.0)
            except subprocess.TimeoutExpired:
                # Escalation is limited to the process group created above.
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10.0)

        if self.log_handle is not None:
            self.log_handle.flush()
            self.log_handle.close()
            self.log_handle = None
        self.process = None

    def __enter__(self) -> "ProfiledServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop()


def make_prompt(max_length: int, args: argparse.Namespace) -> tuple[list[int], dict[str, Any]]:
    """Create one deterministic valid-token prompt; shorter cases use prefixes."""
    from transformers import AutoTokenizer

    print("Loading tokenizer metadata...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    special_ids = set(tokenizer.all_special_ids)
    vocabulary_ids = sorted(set(tokenizer.get_vocab().values()) - special_ids)
    if not vocabulary_ids:
        raise RuntimeError("tokenizer contains no non-special token IDs")

    generator = random.Random(0)
    prompt = [
        vocabulary_ids[generator.randrange(len(vocabulary_ids))]
        for _ in range(max_length)
    ]
    packed = ",".join(map(str, prompt)).encode("ascii")
    metadata = {
        "source": "prefixes_of_one_uniform_random_non_special_token_sequence",
        "seed": 0,
        "candidate_token_ids": len(vocabulary_ids),
        "excluded_special_token_ids": sorted(special_ids),
        "maximum_prompt_sha256": hashlib.sha256(packed).hexdigest(),
    }
    return prompt, metadata


def load_attention_layout(model: str, revision: str) -> tuple[frozenset[int], int]:
    """Read global-layer indices and sliding-window size from model config."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model, revision=revision)
    text = config.get_text_config()
    global_layers = frozenset(
        index
        for index, attention_type in enumerate(text.layer_types)
        if attention_type == "full_attention"
    )
    if not global_layers:
        raise ValueError("model config contains no full-attention layers")
    return global_layers, int(text.sliding_window)


def send_request(
    endpoint: str,
    token_ids: list[int],
    request_id: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Send one non-streaming, one-token completion request."""
    payload = {
        "model": SERVED_MODEL_NAME,
        "prompt": token_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "add_special_tokens": False,
        "request_id": request_id,
        "seed": 0,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        body = json.loads(response.read())
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    usage = body.get("usage") or {}
    metrics = body.get("metrics") or {}
    reported_prompt_tokens = usage.get("prompt_tokens")
    if reported_prompt_tokens != len(token_ids):
        raise RuntimeError(
            f"server reported {reported_prompt_tokens} prompt tokens; "
            f"expected {len(token_ids)}"
        )
    return {
        "request_id": request_id,
        "prompt_tokens": reported_prompt_tokens,
        "completion_tokens": usage.get("completion_tokens"),
        "client_e2e_ms": elapsed_ms,
        "server_ttft_ms": metrics.get("time_to_first_token_ms"),
        "server_queue_ms": metrics.get("queue_time_ms"),
    }


def export_sqlite(nsys: str, report_path: Path) -> Path:
    sqlite_path = report_path.with_suffix(".sqlite")
    command = [
        nsys,
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        f"--output={sqlite_path}",
        str(report_path),
    ]
    completed = run_command(command, timeout_s=900.0)
    (report_path.parent / "nsys-export.log").write_text(
        (completed.stdout or "") + (completed.stderr or ""),
        encoding="utf-8",
    )
    return sqlite_path


def require_gpu_metrics(sqlite_path: Path) -> None:
    """Fail rather than mistake an ordinary CUDA trace for a metrics capture."""
    with sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
        if "GPU_METRICS" not in tables:
            raise RuntimeError("Nsight export has no GPU_METRICS table; check counter permissions")
        count = connection.execute("SELECT COUNT(*) FROM GPU_METRICS").fetchone()[0]
        if not count:
            raise RuntimeError("Nsight export contains no GPU metric samples")


def module_name(marker_text: str | None) -> str | None:
    """Extract vLLM's module path from a layerwise NVTX marker."""
    if not marker_text or "'Module'" not in marker_text:
        return None
    try:
        marker = ast.literal_eval(marker_text)
    except (SyntaxError, ValueError):
        return None
    value = marker.get("Module") if isinstance(marker, dict) else None
    return str(value) if value else None


def layer_from_modules(modules: tuple[str, ...]) -> int | None:
    for module in modules:
        match = LAYER_PATTERN.search(module)
        if match:
            return int(match.group(1))
    return None


def classify_kernel(
    name: str,
    modules: tuple[str, ...],
    global_layers: frozenset[int] = GLOBAL_LAYERS,
) -> tuple[str, int | None]:
    """Map a CUDA kernel to the model operation that launched it."""
    lower_name = name.lower()
    layer = layer_from_modules(modules)

    # Attention is identified by the backend kernel name, then split using the
    # layer index from its enclosing NVTX ranges.
    if any(term in lower_name for term in ATTENTION_KERNEL_TERMS):
        if layer is not None:
            category = "Global attention" if layer in global_layers else "Sliding attention"
            return category, layer
        return "Other", None

    # The module path is more reliable than vendor-specific GEMM kernel names.
    # TP=1 means these linear-module ranges contain no communication collectives.
    if any(
        projection in module
        for module in modules
        for projection in (".qkv_proj", ".q_proj", ".o_proj")
    ):
        return "Attention projection GEMMs", layer
    if any(
        projection in module
        for module in modules
        for projection in (".gate_up_proj", ".down_proj")
    ):
        return "MLP GEMMs", layer
    return "Other", layer


def load_kernel_records(
    sqlite_path: Path,
    global_layers: frozenset[int] = GLOBAL_LAYERS,
) -> list[KernelRecord]:
    """Associate every CUDA kernel with enclosing layerwise NVTX ranges."""
    with sqlite3.connect(sqlite_path) as connection:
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
        nvtx_rows = connection.execute(
            """
            SELECT events.start, events.end, events.globalTid,
                   COALESCE(events.text, strings.value)
            FROM NVTX_EVENTS AS events
            LEFT JOIN StringIds AS strings ON strings.id = events.textId
            WHERE events.end IS NOT NULL
            """
        ).fetchall()

    ranges_by_thread: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for start, end, global_tid, text in nvtx_rows:
        module = module_name(text)
        if module is not None and global_tid is not None:
            ranges_by_thread[int(global_tid)].append((int(start), int(end), module))

    records: list[KernelRecord] = []
    for _, name, duration_ns, launch_ns, global_tid in kernel_rows:
        enclosing = {
            module
            for start, end, module in ranges_by_thread.get(int(global_tid), [])
            if start <= int(launch_ns) <= end
        }
        # Outer-to-inner ordering is convenient when auditing the CSV.
        modules = tuple(sorted(enclosing, key=lambda item: (item.count("."), item)))
        category, layer = classify_kernel(str(name), modules, global_layers)
        records.append(
            KernelRecord(
                name=str(name),
                duration_ns=int(duration_ns),
                modules=modules,
                category=category,
                layer=layer,
            )
        )
    return records


def write_kernel_csv(path: Path, records: list[KernelRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("category", "layer", "duration_us", "kernel", "modules"))
        for record in records:
            writer.writerow(
                (
                    record.category,
                    "" if record.layer is None else record.layer,
                    f"{record.duration_ns / 1_000.0:.6f}",
                    record.name,
                    " | ".join(record.modules),
                )
            )


def summarize_records(
    records: list[KernelRecord], measured_requests: int
) -> dict[str, Any]:
    totals_ns = {category: 0 for category in ALL_CATEGORIES}
    counts = {category: 0 for category in ALL_CATEGORIES}
    attention_without_layer = 0
    for record in records:
        totals_ns[record.category] += record.duration_ns
        counts[record.category] += 1
        if (
            any(term in record.name.lower() for term in ATTENTION_KERNEL_TERMS)
            and record.layer is None
        ):
            attention_without_layer += 1

    per_request_ms = {
        category: total / 1_000_000.0 / measured_requests
        for category, total in totals_ns.items()
    }
    return {
        "kernel_count": len(records),
        "category_kernel_counts": counts,
        "category_ms_per_request": per_request_ms,
        "total_kernel_ms_per_request": sum(per_request_ms.values()),
        "attention_kernels_without_layer": attention_without_layer,
    }


def profile_length(
    server: ProfiledServer,
    args: argparse.Namespace,
    output_dir: Path,
    full_prompt: list[int],
    prompt_length: int,
    global_layers: frozenset[int],
) -> dict[str, Any]:
    """Warm, capture, export, and classify one prompt length."""
    case_dir = output_dir / f"prompt-{prompt_length:06d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"{server.base_url}/v1/completions"
    prompt = full_prompt[:prompt_length]

    print(f"[{prompt_length:>6} tokens] warmup", flush=True)
    warmups = [
        send_request(
            endpoint,
            prompt,
            f"warmup-L{prompt_length}-{index}",
            args.request_timeout,
        )
        for index in range(args.warmup_requests)
    ]

    # Let request logging settle before the capture begins.
    time.sleep(0.25)
    capture_base = case_dir / "capture"
    server.start_capture(capture_base)
    try:
        # `nsys start` returns just before every child process has necessarily
        # observed the collection state.  Without this brief delay, the first
        # few model layers can precede their NVTX ranges in the exported trace.
        time.sleep(0.5)
        print(f"[{prompt_length:>6} tokens] measured capture", flush=True)
        measured = [
            send_request(
                endpoint,
                prompt,
                f"measured-L{prompt_length}-{index}",
                args.request_timeout,
            )
            for index in range(args.measured_requests)
        ]
    finally:
        server.stop_capture()

    report_path = capture_base.with_suffix(".nsys-rep")
    if not report_path.exists():
        raise RuntimeError(f"Nsight did not create {report_path}")
    sqlite_path = export_sqlite(server.nsys, report_path)
    if getattr(server.args, "gpu_metrics", False):
        require_gpu_metrics(sqlite_path)
    records = load_kernel_records(sqlite_path, global_layers)
    summary = summarize_records(records, args.measured_requests)
    if summary["attention_kernels_without_layer"]:
        raise RuntimeError(
            f"{summary['attention_kernels_without_layer']} attention kernels lacked "
            "a layerwise NVTX range; refusing to guess global versus sliding"
        )

    write_kernel_csv(case_dir / "kernels.csv", records)
    result = {
        "prompt_tokens": prompt_length,
        "warmup_requests": warmups,
        "measured_requests": measured,
        **summary,
        "artifacts": {
            "nsys_report": str(report_path),
            "nsys_sqlite": str(sqlite_path),
            "kernel_csv": str(case_dir / "kernels.csv"),
        },
    }
    (case_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def write_summary_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    fieldnames = (
        "prompt_tokens",
        "attention_projection_gemm_ms",
        "mlp_gemm_ms",
        "total_gemm_ms",
        "sliding_attention_ms",
        "global_attention_ms",
        "other_ms",
        "total_kernel_ms",
        "client_e2e_ms",
        "server_ttft_ms",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case in sorted(cases, key=lambda item: item["prompt_tokens"]):
            times = case["category_ms_per_request"]
            measured = case["measured_requests"]
            writer.writerow(
                {
                    "prompt_tokens": case["prompt_tokens"],
                    "attention_projection_gemm_ms": times[
                        "Attention projection GEMMs"
                    ],
                    "mlp_gemm_ms": times["MLP GEMMs"],
                    "total_gemm_ms": times["Attention projection GEMMs"]
                    + times["MLP GEMMs"],
                    "sliding_attention_ms": times["Sliding attention"],
                    "global_attention_ms": times["Global attention"],
                    "other_ms": times["Other"],
                    "total_kernel_ms": case["total_kernel_ms_per_request"],
                    "client_e2e_ms": sum(item["client_e2e_ms"] for item in measured)
                    / len(measured),
                    "server_ttft_ms": sum(item["server_ttft_ms"] for item in measured)
                    / len(measured),
                }
            )


def sliding_pairs(length: int, window: int = SLIDING_WINDOW) -> int:
    """Number of causal query/key pairs in one sliding-attention layer."""
    if length <= window:
        return length * (length + 1) // 2
    return window * length - window * (window - 1) // 2


def linear_fit(x: list[float], y: list[float]) -> list[float]:
    """Return the least-squares line a + b*x evaluated at x."""
    import numpy as np

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    design = np.column_stack((np.ones_like(x_array), x_array))
    intercept, slope = np.linalg.lstsq(design, y_array, rcond=None)[0]
    return list(intercept + slope * x_array)


def set_token_ticks(axis: Any, lengths: list[int]) -> None:
    axis.set_xticks(range(len(lengths)))
    axis.set_xticklabels(
        [f"{length // 1024}K" if length >= 1024 else str(length) for length in lengths],
        rotation=40,
        ha="right",
    )


def plot_results(
    cases: list[dict[str, Any]],
    output_dir: Path,
    sliding_window: int = SLIDING_WINDOW,
) -> None:
    """Create the requested slide-ready plots from classified kernel time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = sorted(cases, key=lambda item: item["prompt_tokens"])
    lengths = [case["prompt_tokens"] for case in cases]
    positions = list(range(len(lengths)))
    values = {
        category: [case["category_ms_per_request"][category] for case in cases]
        for category in ALL_CATEGORIES
    }
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.axisbelow": True,
        }
    )

    # 1. Absolute GPU kernel time, stacked by operation category.
    fig, axis = plt.subplots(figsize=(11, 6.2))
    bottom = [0.0] * len(lengths)
    for category in ALL_CATEGORIES:
        axis.bar(
            positions,
            values[category],
            bottom=bottom,
            width=0.72,
            label=category,
            color=CATEGORY_COLORS[category],
        )
        bottom = [old + new for old, new in zip(bottom, values[category])]
    set_token_ticks(axis, lengths)
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Summed CUDA kernel time per request (ms)")
    axis.set_title("Gemma 4 E2B Prefill Kernel Time by Prompt Length")
    axis.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        ncols=3,
        loc="upper left",
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "absolute_kernel_time_stacked.png")
    plt.close(fig)

    # 2. The same categories as a percentage of total captured kernel time.
    totals = [sum(values[c][i] for c in ALL_CATEGORIES) for i in positions]
    fig, axis = plt.subplots(figsize=(11, 6.2))
    bottom = [0.0] * len(lengths)
    for category in ALL_CATEGORIES:
        percentages = [
            100.0 * value / total
            for value, total in zip(values[category], totals)
        ]
        axis.bar(
            positions,
            percentages,
            bottom=bottom,
            width=0.72,
            label=category,
            color=CATEGORY_COLORS[category],
        )
        bottom = [old + new for old, new in zip(bottom, percentages)]
    set_token_ticks(axis, lengths)
    axis.set_ylim(0, 100)
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Share of summed CUDA kernel time (%)")
    axis.set_title("Gemma 4 E2B Prefill Kernel-Time Composition")
    axis.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        ncols=3,
        loc="upper left",
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "kernel_time_percentage_stacked.png")
    plt.close(fig)

    # 3. GEMMs should be linear in L.  Plot attention projections and MLPs
    # separately, plus a least-squares line through their combined time.
    projection = values["Attention projection GEMMs"]
    mlp = values["MLP GEMMs"]
    total_gemm = [a + b for a, b in zip(projection, mlp)]
    gemm_fit = linear_fit([float(length) for length in lengths], total_gemm)
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    axis.plot(
        lengths,
        projection,
        "o-",
        color=CATEGORY_COLORS["Attention projection GEMMs"],
        label="QKV/Q + output projections",
    )
    axis.plot(
        lengths,
        mlp,
        "s-",
        color=CATEGORY_COLORS["MLP GEMMs"],
        label="MLP gate/up + down",
    )
    axis.plot(
        lengths,
        total_gemm,
        "D",
        color="#263238",
        label="Total measured GEMM",
    )
    axis.plot(
        lengths,
        gemm_fit,
        "--",
        color="#263238",
        label="Linear fit to total",
    )
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Summed CUDA kernel time per request (ms)")
    axis.set_title("GEMM Kernel Time vs. Prompt Length")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plot_dir / "gemm_time_vs_prompt_length.png")
    plt.close(fig)

    # 4. The theoretical sliding-attention workload is quadratic through
    # W=512, then linear. It comes from counting the query-key pairs allowed
    # by the attention mask. A second panel magnifies the transition.
    sliding = values["Sliding attention"]
    sliding_work = [
        float(sliding_pairs(length, sliding_window)) for length in lengths
    ]
    sliding_fit = linear_fit(sliding_work, sliding)
    fig, (full_axis, zoom_axis) = plt.subplots(1, 2, figsize=(12, 5.4))
    for axis in (full_axis, zoom_axis):
        axis.plot(lengths, sliding, "o-", color=CATEGORY_COLORS["Sliding attention"], label="Measured")
        axis.plot(
            lengths,
            sliding_fit,
            "--",
            color="#5D4A00",
            label="Theoretical attention-work fit (quadratic, then linear)",
        )
        axis.axvline(
            sliding_window,
            color="#555555",
            linestyle=":",
            label=f"Window = {sliding_window}",
        )
        axis.set_xlabel("Prompt length (tokens)")
        axis.set_ylabel("Summed CUDA kernel time per request (ms)")
    full_axis.set_title("Full Prompt-Length Range")
    zoom_axis.set_title("Window-Boundary Detail")
    zoom_axis.set_xlim(0, 1100)
    zoom_values = [value for length, value in zip(lengths, sliding) if length <= 1024]
    if zoom_values:
        zoom_axis.set_ylim(bottom=0, top=max(zoom_values) * 1.25)
    full_axis.legend(frameon=False)
    fig.suptitle(
        f"Sliding-Window Attention Time and the {sliding_window}-Token Boundary",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "sliding_attention_vs_prompt_length.png")
    plt.close(fig)

    # 5. Global causal attention retains a quadratic theoretical workload.
    # Its exact query-key pair count is the triangular number L(L+1)/2.
    global_attention = values["Global attention"]
    global_work = [float(length * (length + 1) // 2) for length in lengths]
    global_fit = linear_fit(global_work, global_attention)
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    axis.plot(lengths, global_attention, "o-", color=CATEGORY_COLORS["Global attention"], label="Measured")
    axis.plot(
        lengths,
        global_fit,
        "--",
        color="#7F2717",
        label="Theoretical quadratic attention-work fit",
    )
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Summed CUDA kernel time per request (ms)")
    axis.set_title("Global Attention Kernel Time vs. Prompt Length")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plot_dir / "global_attention_vs_prompt_length.png")
    plt.close(fig)


def create_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = Path(__file__).resolve().parent / "results" / f"{stamp}-prefill-length-sweep"
    else:
        output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.prompt_lengths = sorted(args.prompt_lengths)

    server_command = build_server_command(args)
    if args.dry_run:
        print(shlex.join(server_command))
        return

    output_dir = create_output_dir(args)
    full_prompt, prompt_metadata = make_prompt(max(args.prompt_lengths), args)
    global_layers, sliding_window = load_attention_layout(args.model, args.revision)
    nsys = shutil.which("nsys")
    if not nsys:
        raise FileNotFoundError("nsys was not found on PATH")
    nsys_version = run_command([nsys, "--version"]).stdout.strip()

    results: dict[str, Any] = {
        "schema_version": 1,
        "complete": False,
        "started_at": utc_now(),
        "finished_at": None,
        "model": args.model,
        "revision": args.revision,
        "settings": {
            "gpu": args.gpu,
            "gpu_metrics": args.gpu_metrics,
            "prompt_lengths": args.prompt_lengths,
            "output_tokens": 1,
            "concurrency": 1,
            "token_budget": args.token_budget,
            "warmup_requests": args.warmup_requests,
            "measured_requests": args.measured_requests,
            "eager": True,
            "prefix_caching": False,
            "layerwise_nvtx": True,
            "vllm_model_runner": "legacy attribution mode",
            "global_attention_layers": sorted(global_layers),
            "sliding_window": sliding_window,
        },
        "prompt": prompt_metadata,
        "software": {
            "python": sys.version,
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "vllm": package_version("vllm"),
            "matplotlib": package_version("matplotlib"),
            "nsight_systems": nsys_version,
        },
        "server_command": server_command,
        "cases": [],
        "error": None,
    }
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    try:
        with ProfiledServer(args, output_dir) as server:
            results["nsys_launch_command"] = server.launch_command
            for prompt_length in args.prompt_lengths:
                case = profile_length(
                    server,
                    args,
                    output_dir,
                    full_prompt,
                    prompt_length,
                    global_layers,
                )
                results["cases"].append(case)
                results_path.write_text(
                    json.dumps(results, indent=2) + "\n", encoding="utf-8"
                )

        write_summary_csv(output_dir / "kernel_times.csv", results["cases"])
        if not args.skip_plots:
            plot_results(results["cases"], output_dir, sliding_window)
        results["complete"] = True
    except BaseException as exc:
        results["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        results["finished_at"] = utc_now()
        results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"\nSweep complete: {output_dir}")
    print(f"Summary CSV:   {output_dir / 'kernel_times.csv'}")
    if not args.skip_plots:
        print(f"Plots:         {output_dir / 'plots'}")


if __name__ == "__main__":
    main()
