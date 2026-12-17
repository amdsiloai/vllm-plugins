"""GLM53F_IDX_PAGE32=1: the sparse indexer's paged-MQA kernel pages fixed at 32 cache entries (128 tokens at kpool 4).

vLLM splits a KV block into the largest page its paged-MQA kernels take that divides it (32 or 64 entries,
`get_paged_mqa_page_sizes`). Non-spec runs get 1,152-token blocks (288 entries: 32-entry pages); MTP runs get
1,280-token blocks (the KDA state with draft slots is larger; 320 entries: 64-entry pages), and GLM53F_MLAMONO takes
32-entry pages only, so it is off on every layer of a spec run ("K cache torch.Size([..., 64, 132])"). With this flag
the indexer backend offers 32-entry pages only (vLLM's own paged-MQA kernels take both; non-spec runs already use 32).
"""

import importlib
import inspect

MOD = "vllm.v1.attention.backends.mla.indexer"


def check_internals(log) -> bool:
    try:
        m = importlib.import_module(MOD)
        src = inspect.getsource(m.Glm5NextIndexerBackend.get_supported_kernel_block_sizes)
        if "get_paged_mqa_page_sizes()" not in src:
            log.error("glm53flash: IDX_PAGE32: Glm5NextIndexerBackend.get_supported_kernel_block_sizes changed")
            return False
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: IDX_PAGE32 internals: %s", e)
        return False


def install(log) -> None:
    m = importlib.import_module(MOD)
    cls = m.Glm5NextIndexerBackend
    orig = cls.get_supported_kernel_block_sizes
    said = []

    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        sizes = orig(kv_cache_spec)
        ints = [s for s in sizes if isinstance(s, int)]
        if len(ints) != len(sizes) or not ints:
            return sizes
        out = [min(ints)]
        if not said:
            said.append(1)
            log.info("glm53flash IDX_PAGE32: indexer kernel block sizes %s -> %s tokens", sizes, out)
        return out

    cls.get_supported_kernel_block_sizes = staticmethod(get_supported_kernel_block_sizes)
    log.info("glm53flash: sparse indexer paged-MQA pages fixed at the smallest size (GLM53F_IDX_PAGE32)")
