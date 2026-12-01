"""The decode indexer's top-2048 select on the candidate lists, with the remap and the count clamp folded in:
asm/idx_topk.py's exact radix top-k (blk_out, K = 2048, 16 waves, <= 16384 elements in VGPRs) generated unchanged,
then its asm patched at three anchors (each must match once: a changed generator fails the build, not the results):

1. n = min(lens[row], CAP) (lens = the compaction's raw count, which may exceed the list),
2. the copy-out maps each selected element index e through the row's candidate positions (cpos[row][e], passed in
   the blk_out-unused `tk` pointer) instead of writing e: the remap kernel goes,
3. lane 0 re-zeroes lens[row] (the count) at the end, for the next call (passed again as `tk_lens`).

The rest of the kernargs as idx_topk's: logits = the candidate values [R, CAP] (lstride CAP x 4 B), out_local = the
output top-k rows (local_stride bytes), bt_stride = the live rows.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

from ...asm import idx_topk  # noqa: E402
from ...asm.kmod import Kernel  # noqa: E402

NW, NL, K = 16, 4, 2048
CAP = 4 * NL * 64 * NW          # 16384
S_POS = 62                      # s[62:63] the row's cpos base (unused by idx_topk), then its histogram base
NHC = 16                        # histogram copies per row (dlog.NHC)


def _once(src, pat, repl, flags=0):
    out, n = re.subn(pat, repl, src, flags=flags)
    assert n == 1, f"dtk: anchor {pat!r} matched {n} times (idx_topk changed?)"
    return out


def source(zero_hist=False):
    """zero_hist: patch 4 (re-zero the row's histogram copies, base in `bt`); without it `bt` is not touched"""
    name = "dtk_w16_l4_k2048" + ("_zh" if zero_hist else "")
    d = idx_topk.source(NW, NL, k=K, blk_out=True)
    src = d["src"].replace(d["name"], name)
    # 1: clamp n after the live-rows check (s_cselect_b32 s25, 0, s25)
    src = _once(src, r"(  s_cselect_b32 s25, 0, s25\n)", rf"\1  s_min_u32 s25, s25, {CAP}\n")
    # 2: the copy-out: e = OUT[i] -> cpos[row][e]; the row base once, before the first copy-out slot
    pat = r"(  ds_read_b32 (v\d+), (v\d+) offset:(\d+)\n  s_waitcnt lgkmcnt\(0\)\n)(  s_mov_b64 exec, s\[50:51\]\n)"
    found = re.findall(pat, src)
    assert len(found) == -(-K // (64 * NW)), f"dtk: {len(found)} copy-out slots (idx_topk changed?)"
    head = (f"  s_mul_i32 s{S_POS}, s2, {CAP * 4}\n  s_add_u32 s{S_POS}, s16, s{S_POS}\n"
            f"  s_addc_u32 s{S_POS + 1}, s17, 0\n")

    def rep(m):
        v, a = m.group(2), m.group(3)
        return (m.group(1) + f"  v_lshlrev_b32 {a}, 2, {v}\n  global_load_dword {v}, {a}, s[{S_POS}:{S_POS + 1}]\n"
                f"  s_waitcnt vmcnt(0)\n" + m.group(5))

    first = src.index(found[0][0])
    src = src[:first] + head + src[first:]
    src = re.sub(pat, rep, src)
    # 3: re-zero lens[row] before the blk_out path's s_endpgm (the copy-out's last exec restore, then s_endpgm);
    # 4: and the row's NHC histogram copies (base in the blk_out-unused `bt`, s[12:13]): 1024 threads x 128 B
    zh = zero_hist
    zero_hist = (f"  v_mov_b32 v12, 0\n  v_mov_b32 v13, 0\n  v_mov_b32 v14, 0\n  v_mov_b32 v15, 0\n"
                 f"  s_mul_i32 s{S_POS}, s2, {NHC * 8192}\n  s_add_u32 s{S_POS}, s12, s{S_POS}\n"
                 f"  s_addc_u32 s{S_POS + 1}, s13, 0\n  v_lshlrev_b32 {{a}}, 7, v0\n"
                 + "".join(f"  global_store_dwordx4 {{a}}, v[12:15], s[{S_POS}:{S_POS + 1}] offset:{16 * i}\n"
                           for i in range(8)))
    src = _once(src, r"(  global_store_dword (v\d+), (v\d+), s\[14:15\]\n  s_mov_b64 exec, -1\n)(  s_endpgm\n)",
                lambda m: (m.group(1) + "  v_cmp_eq_u32 vcc, 0, v0\n  s_and_saveexec_b64 s[50:51], vcc\n"
                           f"  v_mov_b32 {m.group(3)}, 0\n  v_mov_b32 {m.group(2)}, s24\n"
                           f"  global_store_dword {m.group(2)}, {m.group(3)}, s[18:19]\n  s_mov_b64 exec, -1\n"
                           + (zero_hist.format(a=m.group(2)) if zh else "") + m.group(4)))
    return dict(name=name, src=src, ka=d["ka"], block=d["block"])


_k = {}


def kernel(zero_hist=False):
    if zero_hist not in _k:
        d = source(zero_hist)
        _k[zero_hist] = (Kernel(d["name"], d["src"], d["ka"]), d)
    return _k[zero_hist]


def select(cval, cnt, cpos, out, rows=None, hist=None):
    """out[r] = the positions of row r's top-2048 candidates (cval [R, CAP], cnt [R] raw counts, re-zeroed here,
    cpos [R, CAP]), -1 past the row's count"""
    k, d = kernel(hist is not None)
    R = out.shape[0] if rows is None else rows
    k(R, d["block"], logits=cval, lens=cnt, valid=_dummy(cval.device, R + 4, 1), req=_dummy(cval.device, R),
      bt=cpos if hist is None else hist, out_local=out, tk=cpos, tk_lens=cnt, lstride=CAP * 4, bt_stride=R, local_stride=out.stride(0) * 4,
      bs_log2=0)


_dm = {}


def _dummy(dev, n, fill=0):
    import torch

    key = (str(dev), fill)
    if key not in _dm or _dm[key].numel() < n:
        _dm[key] = torch.full((max(n, 1024),), fill, dtype=torch.uint8 if fill else torch.int32, device=dev)
    return _dm[key]
