"""Plain-torch decode MoE: undo aiter's weight / scale shuffles (GLM's shapes), dequantise MXFP4, compute in fp32 /
fp64; checks our reading of the layouts against aiter's `fused_moe` output and gives the reference the kernels are
checked against.

GLM-5.3 at TP4, per rank: 257 experts (256 routed + the shared one, fused as id 256), top-9 (8 routed + shared),
w13 [257, 1024, 3072] fp4x2 (gate 512 | up 512 rows of the TP slice, K 6144), w2 [257, 6144, 256] (K 512), E8M0
scales per 32 ([257, 1024, 192], [257, 6144, 16]); out = sum_slots w_slot * (silu(g) * u) @ w2^T.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
import torch  # noqa: E402


FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
WN = ("mlp.experts.routed_experts.w13_weight", "mlp.experts.routed_experts.w2_weight",
      "mlp.experts.routed_experts.w13_weight_scale", "mlp.experts.routed_experts.w2_weight_scale",
      "mlp.gate.weight", "mlp.gate.e_score_correction_bias")


def unshuffle_w13(w):
    b = w.view(torch.uint8)
    e, n2, kb = b.shape
    n0, k0 = n2 // 2 // 16, kb // 64
    return b.view(e, n0, 2, k0, 4, 16, 16).permute(0, 2, 1, 5, 3, 4, 6).reshape(e, n2, kb)


def unshuffle_w2(w):
    b = w.view(torch.uint8)
    e, n, kb = b.shape
    n0, k0 = n // 16, kb // 64
    return b.view(e, n0, k0, 4, 16, 16).permute(0, 1, 4, 2, 3, 5).reshape(e, n, kb)


def unshuffle_s13(s):
    e, n, k = s.shape
    return s.view(e, n // 32, k // 8, 4, 16, 2, 2).permute(0, 6, 1, 4, 2, 5, 3).reshape(e, n, k)


def unshuffle_s2(s):
    e, n, k = s.shape
    return s.view(e, n // 32, k // 8, 4, 16, 2, 2).permute(0, 1, 6, 4, 2, 5, 3).reshape(e, n, k)


def unshuffle_w_sep(w):
    """aiter shuffle_weight(layout=(16, 16)), is_guinterleave=False (the a4w4 'sep' path): [E, N/16, Kb/16, 16 rows,
    16 B] tiles of 16 rows x 16 bytes"""
    b = w.view(torch.uint8)
    e, n, kb = b.shape
    return b.view(e, n // 16, kb // 16, 16, 16).permute(0, 1, 3, 2, 4).reshape(e, n, kb)


def unshuffle_s_sep(s):
    """aiter shuffle_scale, is_guinterleave=False: the 2-D [E N, K/32] scale (padded to 256 rows / 8 columns) viewed
    [sm/32, 2, 16, sn/8, 2, 4] stored as [sm/32, sn/8, 4, 16, 2, 2]"""
    e, n, k = s.shape
    sm, sn = e * n, k
    t = s.reshape(sm // 32, sn // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(sm, sn)
    return t.view(e, n, k)


LAYOUT = {"gu": (unshuffle_w13, unshuffle_w2, unshuffle_s13, unshuffle_s2),
          "sep": (unshuffle_w_sep, unshuffle_w_sep, unshuffle_s_sep, unshuffle_s_sep),
          "sep_native": (unshuffle_w_sep, unshuffle_w_sep, lambda s: s, lambda s: s)}


def dequant(wb, sb):
    lut = FP4.to(wb.device, torch.float64)
    v = torch.stack([lut[(wb & 15).long()], lut[(wb >> 4).long()]], -1).flatten(-2)
    k = v.shape[-1]
    sc = torch.exp2(sb[..., : k // 32].double() - 127)
    return (v.view(*v.shape[:-1], k // 32, 32) * sc.unsqueeze(-1)).flatten(-2)


def mxfp8(x):
    g = x.double().view(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    e = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    q = (g / torch.exp2(e)).clamp(-448, 448).float().to(torch.float8_e4m3fn).double()
    return (q * torch.exp2(e)).view_as(x)


def mxfp4(x, rule="ocp"):
    """MXFP4 e2m1 round trip, block 32, E8M0 scale: 'ocp' 2^(floor(log2 amax) - 2), 'ceil' 2^ceil(log2(amax / 6));
    RNE to the e2m1 grid, saturating at 6"""
    g = x.double().view(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    e = (torch.floor(torch.log2(amax)) - 2) if rule == "ocp" else torch.ceil(torch.log2(amax / 6))
    v = (g / torch.exp2(e)).clamp(-6, 6)
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=x.device)
    a = v.abs().unsqueeze(-1)
    d = (a - grid).abs()
    idx = d.argmin(-1)
    # RNE on ties: prefer the even code (index even)
    tie = (d.topk(2, -1, largest=False).values[..., 1] - d.min(-1).values).abs() < 1e-12
    alt = (idx + 1).clamp(max=7)
    use_alt = tie & (idx % 2 == 1) & ((grid[alt] - a.squeeze(-1)).abs() - d.min(-1).values).abs().lt(1e-12)
    idx = torch.where(use_alt, alt, idx)
    q = grid[idx] * torch.sign(v)
    return (q * torch.exp2(e)).view_as(x)


def _grid_round(v, grid):
    """round |v| to the nearest grid value (ties to the even grid index), sign kept"""
    a = v.abs().unsqueeze(-1)
    d = (a - grid).abs()
    idx = d.argmin(-1)
    dmin = d.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    alt = (idx + 1).clamp(max=grid.numel() - 1)
    tie = ((grid[alt] - a.squeeze(-1)).abs() - dmin).abs() < 1e-12
    idx = torch.where(tie & (idx % 2 == 1) & (alt != idx), alt, idx)
    return grid[idx] * torch.sign(v)


def mxfp6(x):
    """MXFP6 e2m3 round trip, block 32, E8M0 2^ceil(log2(amax / 7.5)) (nothing saturates), RNE on the e2m3 grid"""
    g = x.double().view(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    e = torch.ceil(torch.log2(amax / 7.5)).clamp(-127, 127)
    vals = [m / 8 for m in range(8)] + [(1 + m / 8) * 2 ** k for k in range(3) for m in range(8)]
    grid = torch.tensor(vals, dtype=torch.float64, device=x.device)
    return (_grid_round(g / torch.exp2(e), grid) * torch.exp2(e)).view_as(x)


def moe_ref(x, ids, wts, w, act="none", layout="sep", act_h=None):
    """fp64; act: 'none' (exact activations) or 'mxfp8' / ... (x and h through those round trips); act_h: h's, if
    different"""
    uw13, uw2, us13, us2 = LAYOUT[layout]
    w13, w2 = uw13(w[WN[0]]), uw2(w[WN[1]])
    s13, s2 = us13(w[WN[2]]), us2(w[WN[3]])
    I = w13.shape[1] // 2
    Q = {"mxfp8": mxfp8, "mxfp6": mxfp6, "mxfp4": mxfp4, "mxfp4c": lambda t: mxfp4(t, "ceil")}
    qf = Q.get(act)
    qh = Q.get(act_h, qf)
    xq = qf(x) if qf else x.double()
    out = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.float64, device=x.device)
    for e in torch.unique(ids).tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        gu = xq[rows] @ dequant(w13[e], s13[e]).T
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        if qh:
            h = qh(h)
        out.index_add_(0, rows, (h @ dequant(w2[e], s2[e]).T) * wts[rows, slot].double().unsqueeze(1))
    return out


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()
