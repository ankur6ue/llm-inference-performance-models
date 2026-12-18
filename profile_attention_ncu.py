"""Small, single-process vLLM workload for Nsight Compute.

Launch under ncu with --profile-from-start off and a kernel-name filter for
kernel_unified_attention and reduce_segments. Use the Systems runs for timing:
Compute instruments individual launches and can change their durations.
"""

import argparse
import os

from run_prefill_sweep import MODEL_ID, MODEL_REVISION, make_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["prefill", "split", "unsplit"])
    args = parser.parse_args()
    args.model, args.revision = MODEL_ID, MODEL_REVISION
    prefill = args.case == "prefill"

    # Keep the engine in the calling process so the profiler start/stop
    # commands and the model's CUDA work use the same CUDA context.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    from vllm import LLM, SamplingParams
    import torch

    if args.case == "unsplit":
        # Same override as profile_decode_views.py, now in this process only.
        from triton_2d_plugin.force_triton_2d import register
        register()

    tokens, _ = make_prompt(8192, args)
    llm = LLM(
        model=MODEL_ID, revision=MODEL_REVISION, dtype="bfloat16",
        tensor_parallel_size=1, language_model_only=True,
        max_model_len=8193 if prefill else 8213,
        max_num_seqs=1 if prefill else 4, max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85, enable_chunked_prefill=True,
        enable_prefix_caching=not prefill, enforce_eager=prefill,
        async_scheduling=not prefill,
    )

    # Three output tokens give us one suffix pass (first output token)
    # followed by exactly two decode steps. This keeps the ncu report small.
    params = SamplingParams(temperature=0, seed=0, ignore_eos=True,
                            max_tokens=1 if prefill else 3)
    batches = [1] if prefill else [1, 2, 4]

    def generate(batch):
        prompts = [{"prompt_token_ids": tokens} for _ in range(batch)]
        return llm.generate(prompts, params, use_tqdm=False)

    # Prime the shared prefix and warm every graph shape outside the capture.
    for batch in batches:
        generate(batch)
    torch.cuda.synchronize()

    with torch.cuda.profiler.profile():
        for batch in batches:
            outputs = generate(batch)
            torch.cuda.synchronize()
            cached = [output.num_cached_tokens for output in outputs]
            print(f"{args.case}, batch {batch}: cached tokens {cached}", flush=True)
            if not prefill and cached != [8160] * batch:
                raise RuntimeError("Expected a 32-token suffix in every request")


if __name__ == "__main__":
    main()
