"""Union-gather sparse MLA for prefill: R consecutive query rows share most of their top-2048 keys (union of 4 rows
= 1.39 x 2048, of 8 rows = 1.71 x 2048), and the stock asm kernel is bound by its gather instructions, not by where the
keys come from. So: per group of R rows, gather the union of their keys once and run all R x 16 heads against it,
each row masked to its own keys.

  build_union(kv_indptr, kv_indices, R)  per group: the sorted union of its rows' key ids (padded with -1 to a
                                          multiple of BN) and per key an R-bit mask of the rows that selected it
  umla_fwd(q, kv, u, sm_scale, ...)       attention over the union: QK in fp8 (as stock), P.V in bf16 (or fp8)
"""

import os

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))


def build_union(kv_indptr, kv_indices, R, bn=64):
    """-> dict(ids [G, Umax] int32 (-1 = pad), mask [G, Umax] uint8, cnt [G] int32, R, bn). Rows hold up to K keys
    (kv_indptr gives each row's range; rows with fewer are padded); N is padded to a multiple of R with empty rows."""
    dev = kv_indices.device
    N = kv_indptr.numel() - 1
    ip = kv_indptr.long()
    lens = ip[1:] - ip[:-1]
    K = int(lens.max().item())
    G = (N + R - 1) // R
    pos = torch.arange(K, device=dev)
    ids = torch.full((G * R, K), -1, dtype=torch.int64, device=dev)
    valid = pos[None, :] < lens[:, None]
    src = (ip[:-1, None] + pos[None, :]).clamp(max=kv_indices.numel() - 1)
    ids[:N] = torch.where(valid, kv_indices[src].long(), torch.full_like(src, -1))
    BIG = (1 << 40)
    row = torch.arange(G * R, device=dev) % R
    key = torch.where(ids >= 0, (ids << 3) | row[:, None], torch.full_like(ids, BIG))
    key = key.view(G, R * K).sort(dim=1).values
    kid = key >> 3
    new = torch.ones_like(key, dtype=torch.bool)
    new[:, 1:] = kid[:, 1:] != kid[:, :-1]
    new &= key < BIG
    upos = new.long().cumsum(1) - 1
    cnt = new.sum(1)
    umax = int(cnt.max().item())
    umax = (umax + bn - 1) // bn * bn
    uid = torch.full((G, umax + 1), -1, dtype=torch.int64, device=dev)
    msk = torch.zeros((G, umax + 1), dtype=torch.int64, device=dev)
    ok = key < BIG
    tgt = torch.where(ok, upos, torch.full_like(upos, umax))
    uid.scatter_(1, torch.where(new, tgt, torch.full_like(tgt, umax)), kid)
    msk.scatter_add_(1, tgt, torch.where(ok, 1 << (key & 7), torch.zeros_like(key)))
    return dict(ids=uid[:, :umax].to(torch.int32).contiguous(), mask=msk[:, :umax].to(torch.uint8).contiguous(),
                cnt=cnt.to(torch.int32), R=R, bn=bn, N=N)


@triton.jit
def _union_kernel(ip_ptr, idx_ptr, scr_ptr, uid_ptr, msk_ptr, cnt_ptr, N, umax, R: tl.constexpr, K: tl.constexpr,
                  RK: tl.constexpr, KEY64: tl.constexpr):
    """One group of R rows: sort the (key << 3 | row) of its rows' keys, keep the first of each equal-key run (its
    position = the running count), OR the run's row bits. KEY64: int64 packing (keys >= 2^28)."""
    g = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, RK)
    r = j // K
    i = j % K
    row = g * R + r
    rok = row < N
    s0 = tl.load(ip_ptr + row, mask=rok, other=0)
    s1 = tl.load(ip_ptr + row + 1, mask=rok, other=0)
    ok = rok & (i < s1 - s0)
    kid = tl.load(idx_ptr + s0 + i, mask=ok, other=-1)
    ok = ok & (kid >= 0)
    if KEY64:
        BIG: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        key = tl.where(ok, (kid.to(tl.int64) << 3) | r, BIG)
    else:
        BIG: tl.constexpr = 0x7FFFFFFF
        key = tl.where(ok, (kid << 3) | r, BIG)
    key = tl.sort(key)
    scr = scr_ptr + g * (RK + 8)
    tl.store(scr + 1 + j, key)
    tl.store(scr + 1 + RK + tl.arange(0, 4), tl.full([4], BIG, key.dtype))
    tl.store(scr + tl.arange(0, 1), tl.full([1], -1, key.dtype))
    tl.debug_barrier()
    prev = tl.load(scr + j)
    kid = key >> 3
    valid = key != BIG
    new = valid & ((prev >> 3) != kid)
    pos = tl.cumsum(new.to(tl.int32), 0) - 1
    bits = 1 << (key & 7)
    for d in tl.static_range(1, R):
        nx = tl.load(scr + 1 + j + d)
        bits |= tl.where((nx >> 3) == kid, 1 << (nx & 7), 0)
    tl.store(uid_ptr + g * umax + pos, kid.to(tl.int32), mask=new)
    tl.store(msk_ptr + g * umax + pos, bits.to(tl.uint8), mask=new)
    tl.store(cnt_ptr + g, tl.sum(new.to(tl.int32), 0))


def build_union_triton(kv_indptr, kv_indices, R, bn=64, K=2048, scratch=None, max_id=0, warps=8):
    """build_union on the GPU, no host sync: union buffers sized for the worst case (R x K keys per group). max_id:
    an upper bound of the key ids (>= 2^28: int64 packing in the sort)."""
    dev = kv_indices.device
    N = kv_indptr.numel() - 1
    G = (N + R - 1) // R
    RK = R * K
    umax = RK
    key64 = max_id >= (1 << 28)
    if scratch is None:
        scratch = torch.empty((G, RK + 8), dtype=torch.int64 if key64 else torch.int32, device=dev)
    uid = torch.empty((G, umax), dtype=torch.int32, device=dev)
    msk = torch.empty((G, umax), dtype=torch.uint8, device=dev)
    cnt = torch.empty((G,), dtype=torch.int32, device=dev)
    _union_kernel[(G,)](kv_indptr, kv_indices, scratch, uid, msk, cnt, N, umax, R=R, K=K, RK=RK, KEY64=key64,
                        num_warps=warps)
    return dict(ids=uid, mask=msk, cnt=cnt, R=R, bn=bn, N=N)


@triton.jit
def _umla_kernel(q_ptr, kv_ptr, o_ptr, uid_ptr, msk_ptr, cnt_ptr, N, umax, s_q_row, s_q_h, s_kv, s_o_row, s_o_h,
                 scale, R: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DR: tl.constexpr, BN: tl.constexpr,
                 PV_FP8: tl.constexpr):
    g = tl.program_id(0).to(tl.int64)
    BM: tl.constexpr = R * H
    m = tl.arange(0, BM)
    r = m // H
    h = m % H
    row = g * R + r
    rok = row < N
    dn = tl.arange(0, D)
    dr = tl.arange(0, DR)
    qbase = q_ptr + row[:, None] * s_q_row + h[:, None] * s_q_h
    qn = tl.load(qbase + dn[None, :], mask=rok[:, None], other=0.0)          # [BM, D] fp8
    qr = tl.load(qbase + D + dr[None, :], mask=rok[:, None], other=0.0)      # [BM, DR] fp8
    cnt = tl.load(cnt_ptr + g)
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    n = tl.arange(0, BN)
    for t in range(0, tl.cdiv(cnt, BN)):
        u = t * BN + n
        uok = u < cnt
        kid = tl.load(uid_ptr + g * umax + u, mask=uok, other=0).to(tl.int64)
        bits = tl.load(msk_ptr + g * umax + u, mask=uok, other=0).to(tl.int32)
        kb = kv_ptr + kid[:, None] * s_kv
        kn = tl.load(kb + dn[None, :])                                       # [BN, D] fp8
        kr = tl.load(kb + D + dr[None, :])                                   # [BN, DR] fp8
        s = tl.dot(qn, tl.trans(kn)) + tl.dot(qr, tl.trans(kr))              # [BM, BN] fp32
        mem = ((bits[None, :] >> r[:, None]) & 1) != 0
        s = tl.where(mem & uok[None, :], s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if PV_FP8:
            acc += tl.dot(p.to(kn.dtype), kn)
        else:
            acc += tl.dot(p.to(tl.bfloat16), kn.to(tl.bfloat16))
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + row[:, None] * s_o_row + h[:, None] * s_o_h + dn[None, :], out.to(tl.bfloat16),
             mask=rok[:, None])


def umla_fwd(q, kv, u, sm_scale, q_scale=1.0, kv_scale=1.0, out=None, pv_fp8=False, warps=8, stages=1):
    """q [N, H, 576] fp8, kv [S, 576] (or [S, 1, 576]) fp8, u = build_union(...); out [N, H, 512] bf16. kv_scale
    multiplies the PV result too (V = the latent part of the same fp8 cache rows)."""
    N, H, Dq = q.shape
    kv2 = kv.reshape(kv.shape[0], -1)
    D, DR = 512, Dq - 512
    if out is None:
        out = torch.empty((N, H, D), dtype=torch.bfloat16, device=q.device)
    G, umax = u["ids"].shape
    scale = float(sm_scale) * float(q_scale) * float(kv_scale)
    k = _umla_kernel[(G,)](q, kv2, out, u["ids"], u["mask"], u["cnt"], N, umax, q.stride(0), q.stride(1), kv2.stride(0),
                       out.stride(0), out.stride(1), scale, R=u["R"], H=H, D=D, DR=DR, BN=u["bn"], PV_FP8=pv_fp8,
                       num_warps=warps, num_stages=stages)
    if float(kv_scale) != 1.0:
        out.mul_(float(kv_scale))
    if os.environ.get("UMLA_INFO") and not getattr(umla_fwd, "_info", False):
        umla_fwd._info = True
        print(f"  kernel: regs {k.n_regs}, spills {k.n_spills}, shared {k.metadata.shared}", flush=True)
    return out
