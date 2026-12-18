"""Experiment-only vLLM plugin: select unsplit Triton attention for decode.

The installed Triton backend uses 3D split-KV attention when the number of
sequences is at most ``seq_threshold_3D``. A threshold of zero selects its
existing 2D path for every nonempty batch, without changing vLLM on disk.
The regular scratch allocations still happen, keeping this change narrow.
"""


def register():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder

    original_init = TritonAttentionMetadataBuilder.__init__

    # vLLM plugins can be loaded by multiple worker processes. Guard against
    # registering the wrapper twice within one process.
    if getattr(original_init, "_force_triton_2d", False):
        return

    def init_without_split(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.seq_threshold_3D = 0
        print("Experiment: Triton attention forced to unsplit 2D path", flush=True)

    init_without_split._force_triton_2d = True
    TritonAttentionMetadataBuilder.__init__ = init_without_split
