"""GLM53F_MLAMONO=1: the sparse indexer's decode step as one launch (mlamono/idx.py): `Indexer.forward` of a pure decode
step of 1..16 rows (GLM53F_MLAMONO_MAX) runs the launch instead of wq_b / wk / gate GEMMs, k norm, FWHT quant, weight
scale, kpool update, paged MQA logits, top-k, expand pools; the launch also writes the MLA backend's remapped KV slot
indices (`paged_kv_indices`), and the MLA layer's next `forward_mqa` skips its fit + convert (made to see the remap as
done: `owns_indexer` off for that call, the metadata's remap marks set as its own remap sets them).

Eligible layers (once per layer, the reason logged once when not): 32 heads x 128, kpool 4, top-2048, ue8m0, no
rope part, bf16 unquantized wq_b / wk_weights_proj, the K cache in 32-pool pages, a 4- or 8-slot tail ring (8: MTP). Eligible calls:
the indexer metadata says decode only (no prefill rows), uniform rows (one token a request, or MTP verify rows of up to 4 a request), no padding, and the step has the
tail and MLA metadata. Graph safety: as GLM53F_KDAMONO (a width built at its first eager call; a capture of an unseen
width keeps vLLM's path; the skip flag is host state at capture time, so a captured graph has the launch and no
remap, or vLLM's indexer and its remap).

GLM53F_MLAMONO_CHECK=n: the first n eligible eager calls also run vLLM's path first (K cache pages and tail blocks of
the rows snapshotted, its remap computed by its own functions), then restore and run the launch: logged are the K
cache / ring bytes that differ, the topk rows and KV slots that differ as sets.
"""

import inspect
import os
import time

MOD = "vllm.models.glm5next.common.attention"
BACK = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
_R = {"runner": None, "check": 0, "max": 16, "n": {}, "said": set()}


def check_internals(log) -> bool:
    import importlib

    try:
        m = importlib.import_module(MOD)
        b = importlib.import_module(BACK)
        f = m.Indexer.forward
        params = tuple(p for p in inspect.signature(f).parameters if p != "self")
        if params != ("hidden_states", "qr", "positions", "rotary_emb"):
            log.error("glm53flash: MLAMONO: Indexer.forward takes %s", params)
            return False
        src = inspect.getsource(b.ROCMAiterMLASparseImpl.forward_mqa) if not hasattr(
            b.ROCMAiterMLASparseImpl.forward_mqa, "_glm53f") else None
        if src is not None:
            for s in ("self.owns_indexer", "attn_metadata.remapped_epoch != self.index_epoch",
                      "attn_metadata.remapped_buf is not self.topk_indices_buffer"):
                if s not in src:
                    log.error("glm53flash: MLAMONO: forward_mqa's remap condition changed (%r)", s)
                    return False
        from . import launch  # noqa: F401
        return True
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: MLAMONO internals: %s", e)
        return False


def _count(key, log) -> None:
    n = _R["n"][key] = _R["n"].get(key, 0) + 1
    if n & (n - 1) == 0 and (n >= 64 or key.startswith("fallback")):
        log.info("glm53flash MLAMONO: calls %s", dict(sorted(_R["n"].items())))


def _no(self, why, log):
    if why not in _R["said"]:
        _R["said"].add(why)
        log.warning("glm53flash MLAMONO: %s: vLLM's path (%s)", getattr(self, "prefix", "?"), why)
    return False


def _cache(c):
    kv = c.kv_cache
    if isinstance(kv, (list, tuple)):
        kv = kv[0]
    return kv


def _layer(self, log):
    st = getattr(self, "_glm53f_mlm", None)
    if st is not None:
        return st
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .launch import IdxWeights

    self._glm53f_mlm = False
    if (self.n_head, self.head_dim, self.index_kpool, self.topk_tokens, self.rope_dim) != (32, 128, 4, 2048, 0) \
            or self.scale_fmt != "ue8m0":
        return _no(self, f"indexer {self.n_head} x {self.head_dim}, kpool {self.index_kpool}, top {self.topk_tokens}, "
                         f"rope {self.rope_dim}, {self.scale_fmt}", log)
    for name in ("wq_b", "wk_weights_proj"):
        lin = getattr(self, name)
        if not isinstance(lin.quant_method, UnquantizedLinearMethod) or lin.weight.dtype != torch.bfloat16 \
                or getattr(lin, "bias", None) is not None:
            return _no(self, f"{name} is {type(lin.quant_method).__name__} {lin.weight.dtype}", log)
    kc, tail = _cache(self.k_cache), _cache(self.tail_cache)
    if not isinstance(kc, torch.Tensor) or kc.dtype != torch.uint8 or tuple(kc.shape[1:]) != (32, 132) \
            or kc.stride(0) != 32 * 132:
        return _no(self, f"K cache {getattr(kc, 'shape', None)}", log)
    if not isinstance(tail, torch.Tensor) or tail.dtype != torch.bfloat16 or tail.dim() != 4 \
            or tuple(tail.shape[1:]) not in ((2, 4, 128), (2, 8, 128)) or tail.stride()[2:] != (128, 1):
        return _no(self, f"tail cache {getattr(tail, 'shape', None)}", log)
    w = IdxWeights.make(self.wq_b.weight.detach(), self.wk_weights_proj.weight.detach(),
                        self.index_kpool_compress_gate.detach(), self.k_norm.weight.detach(),
                        self.k_norm.bias.detach(), self.index_kpool_compress_ape.detach())
    mla = self.prefix.rsplit(".indexer", 1)[0] + ".attn"
    import re

    li = re.search(r"layers\.(\d+)\.", self.prefix)
    draft = li is not None and int(li.group(1)) >= int(getattr(self.config, "num_hidden_layers", 1 << 30))
    self._glm53f_mlm = {"w": w, "kc": kc, "tail": tail, "mla": mla, "layer": None, "kv_rows": None,
                        "ring": int(tail.shape[2]), "draft": draft}
    log.info("glm53flash MLAMONO %s: one indexer launch for 1..%d decode rows (MLA layer %s, tail ring %d%s)",
             self.prefix, _R["max"], mla, int(tail.shape[2]), ", MTP drafter layer" if draft else "")
    return self._glm53f_mlm


def _runner(dev, ring=4):
    """The launch builder for a tail ring of `ring` slots (4: plain decode; 8: MTP runs' tail spec)."""
    rs = _R["runner"]
    if rs is None:
        rs = _R["runner"] = {}
    r = rs.get(ring)
    if r is None:
        from .launch import IdxMono

        r = rs[ring] = IdxMono(dev, ring=ring)
    return r


def _why(tag):
    """_step's reason for vLLM's path (counted per reason, capture separately)."""
    _R["why"] = tag


def _step(self, n, positions, lw):
    """The step's IdxStep if it is a pure uniform decode step of n rows, else None."""
    import torch
    from vllm.forward_context import get_forward_context

    from .launch import IdxStep

    fc = get_forward_context()
    md = fc.attn_metadata
    if not isinstance(md, dict):
        return _why("no_md")
    im, tm, am = md.get(self.k_cache.prefix), md.get(self.tail_cache.prefix), md.get(lw["mla"])
    if im is None or tm is None or am is None:
        return _why("md_" + "".join(c for c, v in zip("ita", (im, tm, am)) if v is None))
    if im.num_prefills != 0 or im.num_decode_tokens != n or im.num_decodes < 1 or n % im.num_decodes != 0:
        return _why(f"rows_p{im.num_prefills}_d{im.num_decodes}_t{im.num_decode_tokens}")
    dec = im.decode
    # uniform rows of next_n tokens a request (1: decode; MTP verify: 1 + drafts); the launch builds a pool a
    # predecessor row completes this step (at most one a row: next_n <= KPOOL) and keeps the ring's reads and
    # writes of a request apart (next_n + KPOOL - 1 <= ring)
    nn = n // im.num_decodes
    if dec is None or dec.requires_padding or not dec.decode_is_uniform or max(dec.write_max_decode_len, 1) != nn \
            or nn > 4 or nn + 3 > lw["ring"] or (nn > 1 and lw["draft"] and not _R["draft_rows"]):
        return _why("dec" if dec is None else f"dec_pad{int(dec.requires_padding)}_u{int(dec.decode_is_uniform)}"
                    f"_w{dec.write_max_decode_len}_nn{nn}")
    if getattr(am, "topk_tokens", 2048) != 2048 or getattr(am, "num_prefills", 0) != 0:
        return _why("mla_md")
    if lw["kv_rows"] is None:
        layer = fc.no_compile_layers.get(lw["mla"])
        kv = getattr(layer, "kv_cache", None)
        if isinstance(kv, (list, tuple)):
            kv = kv[0]
        if layer is None or not isinstance(kv, torch.Tensor) or kv.dim() != 3:
            return _why("kv")
        lw["layer"], lw["kv_rows"] = layer, kv.stride(0) // kv.shape[2]
    i32 = (dec.seq_lens, dec.block_table, am.req_id_per_token, am.block_table, am.paged_kv_indptr,
           am.paged_kv_indices, self.topk_indices_buffer)
    i64 = (im.slot_mapping, tm.slot_mapping, positions)
    if any(t.dtype != torch.int32 for t in i32) or any(t.dtype != torch.int64 or not t.is_contiguous() for t in i64):
        return _why("dtypes")
    sl = dec.seq_lens.reshape(-1)
    if sl.shape[0] < n or not sl.is_contiguous():
        return _why("seq_lens")
    if dec.block_table.shape[0] < n:  # ROCm flattens verify rows (a row a token); a native [B, next_n] layout: no
        return _why("dbt_rows")
    return IdxStep(positions[:n], im.slot_mapping[:n], tm.slot_mapping[:n], sl[:n], dec.block_table[:n],
                   self.topk_indices_buffer, am.req_id_per_token[:n], am.block_table, am.paged_kv_indptr[: n + 1],
                   am.paged_kv_indices, int(am.block_size), lw["kv_rows"])


def _sets_differ(a, b):
    return sum(int(set(x.tolist()) != set(y.tolist())) for x, y in zip(a, b))


def _check(self, orig, args, q, x, lw, st, r, log):
    import torch
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        fit_kpool_indices_to_aiter,
        triton_convert_req_index_to_global_index,
    )

    hidden_states, qr, positions, rotary_emb = args
    n = hidden_states.shape[0]
    kc, tail = lw["kc"], lw["tail"]
    live = st.dseq > 0
    pages = st.dbt[live].unique() if bool(live.any()) else st.dbt[:0, 0]
    ks = st.kslot[st.kslot >= 0] // 32
    pages = torch.cat([pages.flatten(), ks]).unique().long()
    tb = (st.tslot[st.tslot >= 0] // lw["ring"]).unique().long()
    k0, t0 = kc[pages].clone(), tail[tb].clone()
    orig(self, hidden_states, qr, positions, rotary_emb)
    k_ref, t_ref = kc[pages].clone(), tail[tb].clone()
    top_ref = self.topk_indices_buffer[:n].clone()
    kv_ref = torch.full_like(st.kvind, -7)
    fit = fit_kpool_indices_to_aiter(self.topk_indices_buffer[:n], 2048)
    triton_convert_req_index_to_global_index(st.req, st.mbt, fit, st.indptr, kv_ref, BLOCK_SIZE=st.kv_bs,
                                             BLOCK_STRIDE_ROWS=st.kv_rows, NUM_TOPK_TOKENS=2048)
    kc[pages], tail[tb] = k0, t0
    r(q, x, lw["w"], kc, tail, st)
    ip = st.indptr.tolist()
    dk = _sets_differ([st.kvind[ip[i]:ip[i + 1]] for i in range(n)], [kv_ref[ip[i]:ip[i + 1]] for i in range(n)])
    symd = [len(set(st.kvind[ip[i]:ip[i + 1]].tolist()) ^ set(kv_ref[ip[i]:ip[i + 1]].tolist())) for i in range(n)]
    msg = (f"glm53flash MLAMONO check {self.prefix} M={n} pools {st.dseq.tolist()}: K cache bytes differing "
           f"{(kc[pages] != k_ref).sum().item()}, ring bytes differing {(tail[tb] != t_ref).sum().item()}, topk rows "
           f"differing as sets {_sets_differ(self.topk_indices_buffer[:n], top_ref)}/{n}, KV slot rows differing "
           f"{dk}/{n} (sym diff {symd})")
    log.info(msg)
    kd, td = (kc[pages] != k_ref).sum().item(), (tail[tb] != t_ref).sum().item()
    if kd > 16 or td > 16:  # which rows: positions / tail slots / K slots / requests of the step
        log.info("glm53flash MLAMONO check %s rows: pos %s tslot %s kslot %s req %s", self.prefix,
                 st.positions[:16].tolist(), st.tslot[:16].tolist(), st.kslot[:16].tolist(), st.req[:16].tolist())
    if max(symd, default=0) > 64:
        log.error("glm53flash MLAMONO check: a row's KV slots differ by more than 64 (%s)", self.prefix)


def _skip_remap(B, log):
    """forward_mqa sees the remap as done when the indexer launch wrote it (the impl's flag, set per call)."""
    orig = B.forward_mqa
    if getattr(orig, "_glm53f_mlm", False):
        return

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if not self.__dict__.pop("_glm53f_remapped", False):
            return orig(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        own = self.owns_indexer
        attn_metadata.remapped_buf = self.topk_indices_buffer
        attn_metadata.remapped_epoch = self.index_epoch
        self.owns_indexer = False
        try:
            return orig(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        finally:
            self.owns_indexer = own

    forward_mqa._glm53f_mlm = True
    forward_mqa._glm53f = getattr(orig, "_glm53f", False)
    B.forward_mqa = forward_mqa


def install(log) -> None:
    import importlib

    import torch

    m = importlib.import_module(MOD)
    b = importlib.import_module(BACK)
    I = m.Indexer
    orig = I.forward
    if getattr(orig, "_glm53f_mlm", False):
        return
    _R["check"] = int(os.environ.get("GLM53F_MLAMONO_CHECK", "0"))
    _R["max"] = int(os.environ.get("GLM53F_MLAMONO_MAX", "16"))
    # the drafter's multi-token pass (MTP layer, one row per verify token) has positions that don't follow its tail
    # slots within a request: vLLM's path there unless GLM53F_MLAMONO_DRAFT_ROWS=1
    _R["draft_rows"] = os.environ.get("GLM53F_MLAMONO_DRAFT_ROWS", "0") == "1"
    _skip_remap(b.ROCMAiterMLASparseImpl, log)

    def forward(self, hidden_states, qr, positions, rotary_emb):
        n = hidden_states.shape[0]
        if not (1 <= n <= _R["max"]) or hidden_states.dim() != 2:
            return orig(self, hidden_states, qr, positions, rotary_emb)
        lw = _layer(self, log)
        if lw is False:
            return orig(self, hidden_states, qr, positions, rotary_emb)
        st = _step(self, n, positions, lw)
        if st is None:
            cap = "_cap" if torch.cuda.is_current_stream_capturing() else ""
            _count(f"fallback_step{cap}:{_R.get('why', '?')}", log)
            return orig(self, hidden_states, qr, positions, rotary_emb)
        r = _runner(hidden_states.device, lw["ring"])
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and (n not in r._kernels or n not in r._scratch):
            _count(f"fallback_capture_{n}", log)
            return orig(self, hidden_states, qr, positions, rotary_emb)
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        q = qr if qr.stride(-1) == 1 and qr.stride(0) % 8 == 0 else qr.contiguous()
        done = False
        if not capturing and n not in r._kernels:
            t0 = time.perf_counter()
            r.scratch(n)
            r.kernel(n)
            torch.cuda.synchronize()
            log.info("glm53flash MLAMONO: width %d built in %.1f s", n, time.perf_counter() - t0)
        elif not capturing and _R["check"] > 0:
            _check(self, orig, (hidden_states, qr, positions, rotary_emb), q, x, lw, st, r, log)
            _R["check"] -= 1
            done = True
        if not done:
            r(q, x, lw["w"], lw["kc"], lw["tail"], st)
        _count("capture" if capturing else "eager", log)
        lw["layer"].impl._glm53f_remapped = True
        return self.topk_indices_buffer

    forward._glm53f_mlm = True
    I.forward = forward
    log.info("glm53flash: sparse indexer decode as one launch for 1..%d rows (GLM53F_MLAMONO; check %d calls)",
             _R["max"], _R["check"])
