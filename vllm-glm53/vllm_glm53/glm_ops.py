"""Small op replacements for the GLM-5.3 ROCm path (bitwise equal to what they replace).

GLM_PADQ=1: aiter's asm sparse MLA takes 16 query heads; with 8 per rank (TP8) vLLM pads q by
`q.repeat_interleave(2, dim=1)` in `AiterMLAHelper.get_mla_padded_q` (a torch elementwise kernel at ~0.7 TB/s:
~227 µs per layer at 16k rows, ~18 ms per prefill chunk). Here the same duplication as a Triton copy (each
(token, head) row of q written to heads 2h and 2h + 1): bitwise equal, 230 -> 35 µs at 16k rows, 115 -> 19 at 8k;
calls under 1024 rows (decode) and every other case go to vLLM's function.
"""

_kernel = None


def _dup_rows(q):
    """q [T, H, D] contiguous -> [T, 2H, D] with head 2h = 2h + 1 = q[:, h] (repeat_interleave(2, dim=1))."""
    global _kernel
    import torch
    import triton

    if _kernel is None:
        import triton.language as tl

        @triton.jit
        def _dup(src, dst, n_rows, W: tl.constexpr, WP: tl.constexpr, BR: tl.constexpr):
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            c = tl.arange(0, WP)
            m = (r[:, None] < n_rows) & (c[None, :] < W)
            v = tl.load(src + r[:, None].to(tl.int64) * W + c[None, :], mask=m)
            base = r[:, None].to(tl.int64) * (2 * W) + c[None, :]
            tl.store(dst + base, v, mask=m)
            tl.store(dst + base + W, v, mask=m)

        _kernel = _dup
    T, H, D = q.shape
    nbytes = D * q.element_size()
    out = torch.empty((T, 2 * H, D), dtype=q.dtype, device=q.device)
    if nbytes % 4 == 0:
        src, dst, W = q.view(torch.int32), out.view(torch.int32), nbytes // 4
    else:
        src, dst, W = q.view(torch.uint8), out.view(torch.uint8), nbytes
    n = T * H
    _kernel[(triton.cdiv(n, 32),)](src, dst, n, W=W, WP=triton.next_power_of_2(W), BR=32, num_warps=4)
    return out


def install_padq():
    from vllm.v1.attention.backends.mla import rocm_aiter_mla as ram

    helper = ram.AiterMLAHelper
    orig = helper.get_mla_padded_q
    if getattr(orig, "_glm", False):
        return

    def get_mla_padded_q(num_heads, q, target_heads=None):
        m = target_heads if target_heads is not None else helper.get_actual_mla_num_heads(num_heads)
        # prefill-sized calls only: below ~1k rows the Triton launch costs more than it saves (1 row: 14 vs 8 µs)
        if (m == 2 * num_heads and q.dim() == 3 and q.shape[0] >= 1024 and q.shape[1] == num_heads
                and q.is_contiguous() and not q.requires_grad):
            return _dup_rows(q)
        return orig(num_heads, q, target_heads)

    get_mla_padded_q._glm = True
    helper.get_mla_padded_q = staticmethod(get_mla_padded_q)
