"""In-graph timestamp kernel (unprofiled per-layer timing in vLLM):
one lane takes a ticket from ring[0] and stores {id, 0, s_memrealtime lo, hi}
at ring + 64 + 16·(ticket & mask). Stream order makes the stamp the time the
previous kernel finished (plus this kernel's dispatch, ~1–2 µs, the same at
every stamp).
"""

from .kmod import KArgs, kernel_source

KA = KArgs(("ring", "ptr"), ("id", "u32"), ("mask", "u32"))


def source(name: str = "mono_stamp"):
    c = [
        "  s_mov_b64 exec, 1",
        "  s_memrealtime s[8:9]",
        "  s_load_dwordx2 s[4:5], s[0:1], 0x0",       # ring
        "  s_load_dwordx2 s[6:7], s[0:1], 0x8",       # id, mask
        "  v_mov_b32 v1, 0",
        "  v_mov_b32 v2, 1",
        "  s_waitcnt lgkmcnt(0)",
        "  global_atomic_add v3, v1, v2, s[4:5] sc0 sc1",
        "  s_waitcnt vmcnt(0)",
        "  v_and_b32 v3, s7, v3",
        "  v_lshlrev_b32 v3, 4, v3",
        "  v_add_u32 v3, 64, v3",
        "  v_mov_b32 v4, s6",
        "  v_mov_b32 v5, 0",
        "  v_mov_b32 v6, s8",
        "  v_mov_b32 v7, s9",
        "  global_store_dwordx4 v3, v[4:7], s[4:5] sc0 sc1",
        "  s_waitcnt vmcnt(0)",
        "  s_endpgm",
    ]
    return dict(name=name, src=kernel_source(name, c, KA, lds=0, vgprs=8, agprs=0, sgprs=16, block=64), ka=KA)


def decode(ring, mask: int):
    """ring (int32 tensor, on host) → list of (id, t in µs) in ticket order (the last mask + 1 stamps)."""
    import torch

    n = int(ring[0].item())
    e = ring[16:].view(-1, 4)[: mask + 1]
    lo = n - min(n, mask + 1)
    rows = [e[i & mask] for i in range(lo, n)]
    if not rows:
        return []
    r = torch.stack(rows).long()
    t = ((r[:, 3] & 0xFFFFFFFF) << 32) | (r[:, 2] & 0xFFFFFFFF)
    return list(zip(r[:, 0].tolist(), (t.double() / 100.0).tolist()))   # 100 MHz
