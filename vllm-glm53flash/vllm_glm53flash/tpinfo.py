"""Per-rank information (TP / DP / EP; log only): one startup summary per process (with any GLM53F flag set), logged
once GLM's model is built (`Glm5NextModel.__init__` returned, the hooks installed); the rank tag and atomic save of
the diagnostic dumps.

The summary resolves what each hook will do at this rank's local shapes: the KDA input projection's N and whether
ours (v5 / D2) or vLLM's serves it, the MLA prefill heads and whether OPUS / our smla runs, the KDA heads and the
prefill path, the MoE's local experts and top-k, whether the fused shared expert (SHX) took effect (vLLM's gate
result), and the GLM53F flags set that do nothing at this shape. It reads module attributes only (no GPU work).
"""

import os

MOD = "vllm.models.glm5next.common.model"
_done = []


def ranks():
    """(tp rank, tp, dp rank, dp, pp rank, pp) of this process, None before vLLM's groups exist."""
    try:
        from vllm.distributed import parallel_state as ps

        tp, dp, pp = ps.get_tp_group(), ps.get_dp_group(), ps.get_pp_group()
        return tp.rank_in_group, tp.world_size, dp.rank_in_group, dp.world_size, pp.rank_in_group, pp.world_size
    except Exception:  # noqa: BLE001
        return None


def rank_tag() -> str:
    """'dp<d>-tp<t>' ('-pp<p>' with PP) for file names; '' on one GPU, so TP1 file names stay as they were."""
    r = ranks()
    if r is None:
        import torch.distributed as dist

        return f"r{dist.get_rank()}" if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1 \
            else ""
    tr, t, dr, d, pr, p = r
    if t * d * p == 1:
        return ""
    return f"dp{dr}-tp{tr}" + (f"-pp{pr}" if p > 1 else "")


def tagged(path: str) -> str:
    """`path` with the rank tag before its extension (unchanged on one GPU)."""
    tag = rank_tag()
    if not tag:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.{tag}{ext}"


def save(obj, path: str) -> None:
    """torch.save through a temp file + rename in the same directory: a reader never sees a partial file."""
    import torch

    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def install(log) -> None:
    import functools
    import importlib

    try:
        D = importlib.import_module(MOD).Glm5NextModel
    except Exception as e:  # noqa: BLE001
        log.debug("glm53flash: no GLM model module (%s): no startup summary", e)
        return
    orig = D.__init__
    if getattr(orig, "_glm53f", False):
        return

    @functools.wraps(orig)
    def __init__(self, *a, **k):
        orig(self, *a, **k)
        if _done:
            return
        _done.append(os.getpid())
        vc = k.get("vllm_config")
        if vc is None:
            from vllm.config import get_current_vllm_config

            vc = get_current_vllm_config()
        try:
            from . import _built

            _built(self, vc, log)                # GLM53F_XTM's refusal under sequence-parallel MoE
        except Exception as e:  # noqa: BLE001
            log.warning("glm53flash: post-build checks failed: %s", e)
        try:
            summary(self, vc, log)
        except Exception as e:  # noqa: BLE001
            log.warning("glm53flash: startup summary failed: %s", e)

    __init__._glm53f = True
    D.__init__ = __init__


def _on(flag):
    return os.environ.get(flag, "0") == "1"


def _hooked(mod, attr, mark="_glm53f"):
    import sys

    m = sys.modules.get(mod)
    obj = m
    for p in attr.split("."):
        obj = getattr(obj, p, None)
    return bool(getattr(obj, mark, False))


def summary(model, vllm_config, log) -> None:
    import importlib

    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention as A

    att = importlib.import_module("vllm.models.glm5next.common.attention")
    M = importlib.import_module(MOD)
    pc = vllm_config.parallel_config
    kda = mla = moe = None
    shapes = set()                                     # (N, K) per partition of every linear on this rank
    for mod in model.modules():
        if kda is None and isinstance(mod, A):
            kda = mod
        elif mla is None and isinstance(mod, att.Glm5NextMLAAttention):
            mla = mod
        elif moe is None and isinstance(mod, M.Glm5NextMoE):
            moe = mod
        n, k = getattr(mod, "output_size_per_partition", None), getattr(mod, "input_size_per_partition", None)
        if isinstance(n, int) and isinstance(k, int):
            shapes.add((n, k))
    r = ranks() or (0, pc.tensor_parallel_size, pc.data_parallel_rank, pc.data_parallel_size, 0, 1)
    parts = [f"tp {r[0]}/{r[1]} dp {r[2]}/{r[3]}" + (f" pp {r[4]}/{r[5]}" if r[5] > 1 else "")
             + (f" ep {moe.ep_rank}/{moe.ep_size}" if moe is not None and getattr(moe, "ep_size", 1) > 1 else "")
             + (" sequence-parallel MoE" if getattr(pc, "use_sequence_parallel_moe", False) else "")]
    noop = []
    kmod = "vllm.models.glm5next.common.kda"

    if kda is not None:                                # KDA input projection
        lin = kda.in_proj_qkvbfg_a
        w = getattr(lin, "weight", None)
        N, K = tuple(w.shape) if w is not None and w.dim() == 2 else ("?", "?")
        from . import _inproj_ok, inproj

        if not _hooked(kmod, "_Glm5NextMergedColumnParallelLinear.forward"):
            ip = "vLLM's"
        elif not _inproj_ok(lin):
            ip = "vLLM's (shape / quant unsupported)"
            noop.append("INPROJ (N % 32, K % 256, bf16 unquantized)")
        else:
            try:
                from .kernels import gemm_d2

                gemm_d2.gemm_source(N, K, M=128)
                d2 = f"d2 {inproj.D2_MIN}..{inproj.D2_MAX} rows"
            except AssertionError:
                d2 = "no d2 at this N"
            v5 = f"v5 {inproj.V5_MIN}..{inproj.MAX_ROWS} rows" if inproj.V5_MIN <= inproj.MAX_ROWS else "v5 off"
            xtm = _hooked("aiter.ops.mhc", "mhc_pre_big_fuse_rmsnorm")
            ip = f"ours ({v5}, {d2}{', x tile-major' if xtm else ''})"
        if _on("GLM53F_XTM") and not (ip.startswith("ours") and _hooked("aiter.ops.mhc", "mhc_pre_big_fuse_rmsnorm")):
            noop.append("XTM")
        parts.append(f"in_proj N {N} K {K}: {ip}")
        H = kda.local_num_heads
        if _hooked(kmod, "chunk_kda_with_fused_gate"):
            from .kda import BACKEND

            kp = f"Kimi {BACKEND}"
            if getattr(A._forward, "_glm53f_fuse", False):
                from .kernels.kprol import VARIANT

                kp += f" + conv in prologue (KPROL {VARIANT})"
        else:
            kp = "GLM's"
        parts.append(f"KDA heads {H}: {kp}")

    if mla is not None:                                # MLA sparse prefill
        h = mla.num_local_heads
        try:
            from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

            qh = AiterMLAHelper.get_actual_mla_num_heads(h)
        except Exception:  # noqa: BLE001
            qh = h
        from . import mla as ml

        if _hooked(ml.OPS, "rocm_sparse_attn_prefill"):
            own = ml.OWN and qh == 64
            mp = f"OPUS from {ml.MIN_QUERIES} q" + (f", smla from {ml.OWN_MIN}" if own else "")
            if ml.OWN and not own:
                noop.append(f"MLA_OWN (smla needs 64 heads, has {qh})")
        else:
            mp = "vLLM's"
        parts.append(f"MLA heads {h}" + (f" (padded {qh})" if qh != h else "") + f": {mp}")

    if moe is not None:                                # routed MoE
        e = getattr(moe, "experts", None)
        re = getattr(e, "routed_experts", e)
        shx = bool(getattr(moe, "is_fused_shared_expert_enabled", False))
        parts.append(f"MoE experts {getattr(re, 'local_num_experts', '?')} of {getattr(re, 'global_num_experts', '?')}"
                     f" local, top-k {getattr(re, 'top_k', '?')}, shared expert {'fused' if shx else 'separate'}")
        if _on("GLM53F_SHX") and not shx:
            noop.append("SHX (vLLM's fused-shared-expert gate: off)")

    if _on("GLM53F_FP8CFG") and _hooked("aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale", "_get_config"):
        from .fp8cfg import MODS, TUNED

        keys = [k for k in TUNED[MODS[0]]] + [k for k in TUNED[MODS[1]]]
        hit = [k for k in TUNED[MODS[0]] if k in shapes] + [k for k in TUNED[MODS[1]] if (k[0], 2 * k[1]) in shapes]
        if not hit:
            noop.append("FP8CFG (no linear with a tuned (N, K))")
        else:
            parts.append(f"FP8CFG keys {len(hit)} of {len(keys)}")

    log.info("glm53flash startup %s", "; ".join(parts))
    flags = " ".join(f"{k[7:]}={v}" for k, v in sorted(os.environ.items()) if k.startswith("GLM53F_"))
    log.info("glm53flash startup tp %d dp %d: set but no-op at this shape: %s; flags: %s", r[0], r[2],
             ", ".join(noop) or "none", flags or "none")
