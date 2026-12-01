"""GLM_DEC_IDX=1: the decode indexer by our kernels: the paged logits (kernels/indexer/dlog.py v3: each request's K
read once for its 1 + MTP rows, + the 11-bit key histograms) and the top-2048 (kernels/indexer/dtopk.Select:
threshold, compaction, asm/idx_topk.py on the candidates, remap) in place of vLLM's `rocm_fp8_paged_mqa_logits`
+ `rocm_aiter_ops.indexer_top_k_decode`, the two module-level calls of the decode branch of
`rocm_aiter_sparse_attn_indexer`. So both the FULL decode graphs and the mixed steps' decode rows
(glm_sp._indexer_decode) take them; everything else (prefill, the MTP draft model's indexer, shapes we don't
handle) stays on vLLM's.

Conditions (else vLLM's): the target model (not inside the MTP draft's forward), an odd MTP depth (rows come as
1 + MTP consecutive rows per request, an even count: MTP 3 one launch of 4 rows, MTP 5 rows 0-3 then 4-5, dlog.parts),
next_n 1, R a multiple of the rows per request, 32 heads x 128, block size 64 SHUFFLE cache, compress ratio 1. Eager calls (mixed steps, warm-up) also check the row grouping on the GPU (a sync;
GLM_DEC_IDX_CHECK=0 skips it) and fall back when it doesn't hold; graph replays can't check (uniform decode batches
always have the grouping).
"""

import os
import sys

_CHECK = os.environ.get("GLM_DEC_IDX_CHECK", "1") == "1"
_OVF = os.environ.get("GLM_DEC_IDX_OVF", "0") == "1"      # debug: read dtopk's overflow flag in every eager call
_st = {"draft": 0, "nn": None, "on": False, "last": None, "warned": set(), "calls": [0, 0]}
_sels = {}
_mods = {}


def _log():
    from vllm.logger import init_logger

    return init_logger("vllm.glm")


def _warn(key, msg, *a):
    if key not in _st["warned"]:
        _st["warned"].add(key)
        _log().warning("glm dec_idx: " + msg, *a)


def _kernels():
    """kernels/indexer/dlog.py with DLOG_V=3 (the version is fixed at import) and dtopk.py"""
    if not _mods:
        import importlib.util

        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "indexer")
        spec = importlib.util.spec_from_file_location(f"{__package__}.kernels.indexer._dlog_v3",
                                                      os.path.join(d, "dlog.py"))
        mod = importlib.util.module_from_spec(spec)
        old = os.environ.get("DLOG_V")
        os.environ["DLOG_V"] = "3"
        try:
            spec.loader.exec_module(mod)
        finally:
            if old is None:
                os.environ.pop("DLOG_V", None)
            else:
                os.environ["DLOG_V"] = old
        from .kernels.indexer import dtopk

        _mods["dlog"], _mods["dtopk"] = mod, dtopk
    return _mods["dlog"], _mods["dtopk"]


MAX_ROWS = 512          # the size condition's bound at max_model_len 1M (R x max_model_len x 4 B < 2 GiB)


def _sel(rows, device):
    """one Select for every row count (the calls run one after another on one stream; each uses rows [0, R) of
    the buffers, and the threshold kernel re-zeroes what it used): per-capture-size buffers cost 256 KB a row, 2.7
    GB of KV cache over vLLM's 49 capture sizes"""
    key = str(device)
    if key not in _sels:
        _, dt = _kernels()
        _sels[key] = dt.Select(MAX_ROWS, device, _kernels()[0].NHC)
    return _sels[key] if rows <= MAX_ROWS else None


def _warm(device):
    """build the kernels and run the chain once on a tiny dummy batch (no compile / module load during capture)"""
    import torch

    dl, dt = _kernels()
    R, mml = _st["nn"], 4096                    # one request (a multiple of dcmp's 4096-value blocks)
    q = torch.zeros((R, 1, 32, 128), dtype=torch.float8_e4m3fn, device=device)
    kv = torch.zeros((2, 64, 132), dtype=torch.uint8, device=device)
    w = torch.zeros((R, 32), dtype=torch.float32, device=device)
    lens = torch.arange(61, 61 + R, dtype=torch.int32, device=device)
    bt = torch.zeros((R, 2), dtype=torch.int32, device=device)
    sel = dt.Select(R, device, dl.NHC)
    lg = torch.empty((R, mml), dtype=torch.float32, device=device)
    out = torch.empty((R, 2048), dtype=torch.int32, device=device)
    dl.paged_mqa_logits(q, kv, w, lens, bt, max_model_len=mml, out=lg, hist=sel.hist, nn=R)
    sel(lg, lens, out)
    torch.cuda.synchronize(device)


def install():
    import torch
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v32.amd import model as m
    from vllm.models.deepseek_v32.amd import mtp
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    orig_logits = ops.rocm_fp8_paged_mqa_logits
    if getattr(orig_logits, "_glm", False):
        return
    orig_topk = rocm_aiter_ops.indexer_top_k_decode
    dl, _ = _kernels()

    # the spec config at model build (the current vLLM config is set there) + kernel warm-up
    orig_init = m.DeepseekV32Model.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        from vllm.config import get_current_vllm_config

        sc = get_current_vllm_config().speculative_config
        n = 1 + (sc.num_speculative_tokens if sc is not None and sc.method == "mtp" else 0)
        _st["nn"] = n
        if n % 2:
            _warn("nn", "rows per request %d (MTP), the kernels need an even count: vLLM's decode indexer stays", n)
            return
        try:
            _warm(torch.device("cuda", torch.cuda.current_device()))
            if os.environ.get("GLM_DCP_LSEL", "1") == "1":       # the fused DCP local select: built + its scratch at
                from .kernels.indexer import dlsel                 # the most rows, before any graph capture

                dlsel.kernel()
                dlsel._scratch(torch.device("cuda", torch.cuda.current_device()), MAX_ROWS)
            if os.environ.get("GLM_DCP_GSEL", "1") == "1":       # (its global select too: built before any capture)
                from .kernels.indexer import dlsel

                dlsel.gkernel()
                dlsel._scratch(torch.device("cuda", torch.cuda.current_device()), MAX_ROWS)
            _st["on"] = True
            _log().info("glm dec_idx: on (rows per request %d, kernels built)", n)
        except Exception as e:  # noqa: BLE001 (never take the server down: stay on vLLM's)
            _st["nn"], _st["on"] = None, False
            _log().warning("glm dec_idx: warm-up failed, vLLM's decode indexer stays: %s: %s", type(e).__name__, e)

    __init__._glm = True
    m.DeepseekV32Model.__init__ = __init__

    # the MTP draft's forward: its indexer stays on vLLM's (its rows aren't 1 + MTP per request)
    orig_fwd = mtp.DeepseekV32MTP.forward

    def forward(self, *args, **kwargs):
        _st["draft"] += 1
        try:
            return orig_fwd(self, *args, **kwargs)
        finally:
            _st["draft"] -= 1

    forward._glm = True
    mtp.DeepseekV32MTP.forward = forward

    def logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata, max_model_len, *,
               compress_ratio=1, cache_layout=None):
        _st["last"] = None
        nn = _st["nn"] or dl.NN
        conds = {
            "mtp": _st["on"], "target": not _st["draft"],
            "q": q_fp8.dim() == 4 and tuple(q_fp8.shape[1:]) == (1, 32, 128),
            "rows": q_fp8.shape[0] % nn == 0 and q_fp8.shape[0] > 0,
            "ratio": compress_ratio == 1, "layout": cache_layout in (None, "SHUFFLE"),
            # vLLM's cache is [pages, 64, 1, 132] (a unit head axis; 3-D views are accepted too): the kernel reads
            # the base and the page stride only
            "kv": kv_cache_fp8.dtype == torch.uint8 and tuple(kv_cache_fp8.shape[1:]) in ((dl.BS, 132), (dl.BS, 1, 132))
            and kv_cache_fp8.stride(1) == 132,
            "meta": context_lens.numel() == q_fp8.shape[0] and block_tables.shape[0] == q_fp8.shape[0],
            # dlog's store offsets are 32-bit: R x max_model_len x 4 B < 2 GiB (R < 512 rows = 128 requests at 1M;
            # vLLM's warm-up runs 1024 rows)
            "size": q_fp8.shape[0] * max_model_len * 4 < 2**31,
        }
        ok = all(conds.values())
        if not ok and _st["on"] and not _st["draft"]:
            bad = ",".join(k for k, v in conds.items() if not v)
            _warn(f"cond:{bad}", "vLLM's for calls failing %s: q %s %s, kv %s %s, lens %s, bt %s, ratio %s, layout %r",
                  bad, tuple(q_fp8.shape), q_fp8.dtype, tuple(kv_cache_fp8.shape), kv_cache_fp8.dtype,
                  tuple(context_lens.shape), tuple(block_tables.shape), compress_ratio, cache_layout)
        capturing = torch.cuda.is_current_stream_capturing()
        if ok and not capturing:
            _sel(q_fp8.shape[0], q_fp8.device)            # buffers before any capture of this row count
        rows = _st.get("rows")
        if ok and rows is None and not capturing:
            rows = _rows_from_metadata(q_fp8.shape[0])
        if ok and rows == "no":                              # the caller knows the rows aren't nn a request
            ok = False
        if (ok and _CHECK and not capturing and rows != "yes"
                and not dl.check_rows(context_lens.reshape(-1), block_tables, nn)):
            _warn("rows", "an eager call's rows are not %d per request (shape %s): vLLM's for such calls",
                  nn, tuple(q_fp8.shape))
            ok = False
        R = q_fp8.shape[0]
        if ok and (R > MAX_ROWS or (capturing and str(q_fp8.device) not in _sels)):
            _warn(f"cap{R}", "no buffers for %d rows before capture: vLLM's in that graph", R)
            ok = False
        if not ok:
            _st["calls"][1] += 1
            _count()
            return orig_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata,
                               max_model_len, compress_ratio=compress_ratio, cache_layout=cache_layout)
        sel = _sel(R, q_fp8.device)
        if _OVF and not capturing and "ovf" not in _st and sel.status.item():      # debug: a sync per eager call
            _st["ovf"] = 1
            _log().warning("glm dec_idx: top-k near-tie candidates dropped (before this call: %d rows, longest context "
                           "%d)", R, int(context_lens.max()))
        out = ops._decode_logits_workspace(R, max_model_len)
        dl.paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len=max_model_len,
                            out=out, hist=sel.hist, nn=nn)
        _st["last"] = (out.data_ptr(), tuple(out.shape), sel)
        _st["calls"][0] += 1
        if capturing:
            _st["captured"] = _st.get("captured", 0) + 1
        _count()
        return out

    def topk(logits, next_n, seq_lens, topk_indices, topk_tokens, stable=False, values=None):
        last, _st["last"] = _st["last"], None
        if last is not None and logits.data_ptr() == last[0] and tuple(logits.shape) == last[1]:
            sel = last[2]
            if next_n == 1 and topk_tokens == 2048 and not stable and values is None:
                return sel(logits, seq_lens, topk_indices)
            sel.stages(logits, seq_lens, topk_indices)["thresh"]()          # re-zero the histograms
        return orig_topk(logits, next_n, seq_lens, topk_indices, topk_tokens, stable=stable, values=values)

    logits._glm = True
    n = 0
    for mod in list(sys.modules.values()):                # every vllm module holding the function by name
        if getattr(mod, "__name__", "").startswith("vllm") and getattr(mod, "rocm_fp8_paged_mqa_logits", None) \
                is orig_logits:
            mod.rocm_fp8_paged_mqa_logits = logits
            n += 1
    rocm_aiter_ops.indexer_top_k_decode = staticmethod(topk)
    _log().info("glm dec_idx: hooks installed (logits in %d modules, top-k); active once the model is built", n)


def _count():
    n = _st["calls"][0] + _st["calls"][1]
    if n & (n - 1) == 0 and n >= 16:                     # powers of two: a trace of what took which path
        _log().info("glm dec_idx: %s", stats())


def _rows_from_metadata(R):
    """no caller said (vLLM's own indexer op, e.g. an eager pure-decode step): from the step's indexer decode metadata
    (host bools and shapes only: no device read): "yes" when the decode rows are uniform (requires_padding False) and
    they are these R rows, "no" otherwise (vLLM's kernels); None without such metadata (the checked path)"""
    try:
        from vllm.forward_context import get_forward_context

        amd = get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001
        return None
    if isinstance(amd, list):
        amd = amd[0] if amd else None
    if not isinstance(amd, dict):
        return None
    NN = _st["nn"] or _kernels()[0].NN
    dec = [m.decode for m in amd.values() if getattr(getattr(m, "decode", None), "requires_padding", None) is not None]
    if not dec:
        return None
    if all(not d.requires_padding and d.decode_lens.shape[0] * NN == R for d in dec):
        return "yes"
    return "no"                     # padded (uneven drafts) or not these rows: vLLM's kernels, no check (no sync)


class rows:
    """`with glm_dec.rows(True):` around a decode-indexer call whose caller knows from host-side metadata that the rows
    come 1 + MTP a request (vLLM's decode metadata without requires_padding): the eager check (dlog.check_rows, a GPU sync
    per index layer: in mixed steps 21 a step, each draining the queue so the CPU can't run ahead) is skipped;
    rows(False): they don't (native prefill rows): vLLM's kernels without the check"""

    def __init__(self, grouped):
        self.v = "yes" if grouped else "no"

    def __enter__(self):
        self.prev, _st["rows"] = _st.get("rows"), self.v

    def __exit__(self, *exc):
        _st["rows"] = self.prev


def stats() -> str:
    # dtopk's sticky status flag (a row had more than CAP - 2048 keys in its 22-bit cut bin, some of these near-ties
    # dropped), read in eager calls only (a sync)
    import torch

    of = "?" if torch.cuda.is_current_stream_capturing() else \
        sum(int(s.status.item()) for s in _sels.values())
    return (f"calls ours {_st['calls'][0]} (in graph captures {_st.get('captured', 0)}), vLLM's {_st['calls'][1]} "
            f"(draft depth now {_st['draft']}), top-k overflow {of}")
