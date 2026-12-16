"""GEMM v5: persistent bf16 GEMM for gfx950, y[M, N] = x[M, K] @ w[N, K].T, fp32 accumulation.

One workgroup per CU (CTAS) loops over its tiles (tile = XCD block + slot + k x slots) and pipelines across tiles:
the loads of the next tile's first NBUF - 1 steps are issued during the current tile's last steps (the pointers switch
to the next tile after the current tile's last load), so the next tile's MFMAs start right after the epilogue, and the
stores drain under them.

The waits count loads and stores together in issue order (`vmcnt`): a wait for a load issued after the epilogue's stores
also waits for the stores. Here the first such wait is at the barrier of step NBUF - 2 of the next tile, so the stores
get about two steps to drain. The counts are exact: the epilogue is branch-free (columns past N store at an out-of-range
offset, so every tile issues the same stores), the body's waits are computed from a steady state (the body generated
twice, the second copy emitted and checked against a third), and the prologue issues the body tail's sequence: the first
NBUF - 1 steps' loads, then as many dropped stores as an epilogue.

Fixed configuration: 256 x 320, wave 64 x 160, ladder order, SPREAD + MIX, 16-byte permlane-paired stores.
"""

import math

from ._common import divmagic
from ..asm import KArgs, Kernel, kernel_source, rsrc

KA = KArgs(("w", "ptr"), ("x", "ptr"), ("y", "ptr"), ("M", "u32"), ("N", "u32"), ("tiles", "u32"), ("per", "u32"),
           ("clk", "ptr"))
KS = 32
OOR = 0x40000000                                # soffset of a dropped store (y must be smaller)


def gemm_source(N: int, K: int, BM: int = 256, BN: int = 320, WM: int = 4, WN: int = 2, NBUF: int = 4,
                GM: int = 4, HP: int = 1, CTAS: int = 256, knock: str = "", CLK: int = 0,
                SHX: int = 1, LOOP: int | None = None) -> dict:
    kn = set(filter(None, knock.split(",")))
    KT0 = K // KS
    # LOOP U: the K loop's steady-state steps as a loop over U-step chunks (identical code; default for K > 4096);
    # 0: fully unrolled (in_proj)
    U = (8 if KT0 > 128 else 0) if LOOP is None else LOOP
    assert kn <= {"mfma", "mem", "lds", "epi", "hot"}, kn
    assert K % KS == 0 and BM % (16 * WM) == 0 and BN % (32 * WN) == 0 and WM & (WM - 1) == 0
    assert N % 32 == 0 and CTAS % 8 == 0
    TILEB = 1024                                # 16 rows x 32 K x 2 B
    Np = -(-N // BN) * BN
    KT = K // KS
    waves = WM * WN
    TBm, NBn = BM // WM // 16, BN // WN // 16
    NP = NBn // 2                               # column pairs per step
    assert 1 <= HP < NP and NBn % 2 == 0 and (KT * NP) % 2 == 0
    XT, WT = BM // 16, BN // 16                 # 1 KB tiles per stage
    T = XT + WT
    L = -(-T // waves)                          # loads per wave and step; the last may be EXEC-masked
    assert L <= NP, "SPREAD issues one load per column pair"
    SB = T * TILEB
    lds = NBUF * SB
    assert lds <= 160 * 1024 and 3 <= NBUF and KT >= NBUF and KT % NBUF == 0 and KT % 2 == 0, lds
    NTN = Np // BN
    assert GM & (GM - 1) == 0
    ROWB = KT * TILEB                           # tile-major: bytes per 16-row block; + TILEB per K step
    S = CTAS // 8                               # workgroups per XCD
    name = (f"gemm_bf16_v5_n{N}_k{K}_m{BM}_b{BN}_w{WM}x{WN}_s{NBUF}_g{GM}_h{HP}_c{CTAS}"
            + ("_k" + "".join(sorted(kn)) if kn else "") + ("_clk" if CLK else "") + ("" if SHX else "_rmx") + (f"_l{U}" if U else ""))
    agprs = TBm * NBn * 4
    lt = [[i * waves + w for i in range(L)] for w in range(waves)]
    xoffs = sorted({(t if t < XT else t - XT) - w for w in range(waves) for t in (lt[w]) if t < T})
    assert all(o % waves == 0 for o in xoffs)
    offs = sorted({o // waves for o in xoffs})
    masked = [w for w in range(waves) if lt[w][-1] >= T]
    assert all(t < T for w in range(waves) for t in lt[w][:-1])
    for w in range(waves):
        for i in range(L):
            if lt[w][i] < T:
                assert (lt[w][i] < XT) == (lt[0][i] < XT), "x / w split differs between waves"
    vl, vr, vg, v16 = 1, 2, 3, 4
    vLX = 5
    vLW = vLX + NBUF
    vO = vLW + NBUF
    vOX = vO + len(offs)                        # SHX 0: row-major x offsets (16-row tile i waves): r 2K + 16 g
    xrels = sorted({(lt[0][i]) // waves for i in range(L) if lt[0][i] < XT})
    vOR = vOX + (0 if SHX else len(xrels))
    vC = vOR + TBm                              # lane column byte offset of the paired stores
    vX = (vC + 2) // 2 * 2                      # x operands, 2 buffers x TBm x 4
    vW = vX + 8 * TBm                           # w ring, 2 pair slots x 2 x 4
    vgprs = vW + 16
    t = list(range(vX + 4 * TBm, vX + 8 * TBm))  # x buffer 1: free during the epilogue (x buffer 0 holds step 0)
    assert len(t) >= 13
    assert vgprs + agprs <= 256, (vgprs, agprs)
    mg, sh = divmagic(GM * NTN, 1 << 20)
    NST = NBn // 2 * TBm                        # stores per wave and tile

    c = []
    A = c.append

    def coords(src, dm, dn):
        return [f"  s_mul_hi_u32 s35, {src}, {mg:#x}",
                f"  s_lshr_b32 s35, s35, {sh}",
                f"  s_mul_i32 s36, s35, {GM * NTN}",
                f"  s_sub_u32 s36, {src}, s36",
                f"  s_and_b32 s37, s36, {GM - 1}",
                f"  s_lshr_b32 s36, s36, {GM.bit_length() - 1}    // n-tile",
                f"  s_mul_i32 s35, s35, {GM}",
                "  s_add_u32 s35, s35, s37                       // m-tile",
                f"  s_mul_i32 {dm}, s35, {BM}",
                f"  s_mul_i32 {dn}, s36, {BN}"]

    def pointers(dm, dn, xd, wd):
        return [f"  s_mul_i32 s36, {dm}, {ROWB // 16}",
                "  s_add_u32 s36, s36, s55",
                f"  s_add_u32 s{xd}, s6, s36",
                f"  s_addc_u32 s{xd + 1}, s7, 0",
                f"  s_mul_i32 s36, {dn}, {ROWB // 16}",
                "  s_add_u32 s36, s36, s55",
                f"  s_add_u32 s{wd}, s4, s36",
                f"  s_addc_u32 s{wd + 1}, s5, 0"]

    A("  s_load_dwordx8 s[4:11], s[0:1], 0x0           // w, x, y, M, N")
    A("  s_load_dwordx2 s[12:13], s[0:1], 0x20         // tiles, per")
    if CLK:
        A("  s_load_dwordx2 s[14:15], s[0:1], 0x28         // clk")
        A("  s_memtime s[72:73]")
        A("  s_memrealtime s[74:75]")
    A("  v_readfirstlane_b32 s48, v0")
    A("  s_lshr_b32 s48, s48, 6                        // wave index")
    A(f"  v_and_b32 v{vl}, 63, v0")
    A(f"  v_and_b32 v{vr}, 15, v{vl}")
    A(f"  v_lshrrev_b32 v{vg}, 4, v{vl}")
    A(f"  v_lshlrev_b32 v{v16}, 4, v{vl}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_and_b32 s21, s2, 7")
    A("  s_mul_i32 s21, s21, s13                       // XCD block: (wg % 8) per")
    A("  s_add_u32 s16, s21, s13")
    A("  s_min_u32 s16, s16, s12                       // end of the block")
    A("  s_lshr_b32 s20, s2, 3")
    A("  s_add_u32 s20, s20, s21                       // first tile: block + wg / 8")
    A("  s_cmp_lt_u32 s20, s16")
    A("  s_cbranch_scc1 .Lwork")
    A("  s_endpgm")
    A(".Lwork:")
    c += coords("s20", "s23", "s24")
    A(f"  s_and_b32 s25, s48, {WM - 1}                  // wm")
    A(f"  s_lshr_b32 s26, s48, {WM.bit_length() - 1}    // wn")
    A("  s_mul_i32 s44, s10, s11")
    A("  s_lshl_b32 s44, s44, 1")
    c += rsrc(40, 8, nbytes_sgpr=44)
    A(f"  s_mul_i32 s55, s48, {ROWB}                    // this wave's row tile")
    c += pointers("s23", "s24", 50, 52)
    A("  s_lshl_b32 s54, s48, 10                       // LDS: wave KB")
    if masked:
        A(f"  s_cmp_lt_u32 s48, {min(masked)}")
        A("  s_cselect_b64 s[46:47], -1, 0               // EXEC of the last load")
    for n, o in enumerate(offs):
        A(f"  v_add_u32 v{vO + n}, {o * waves * ROWB}, v{v16}")
    if not SHX:                                 # a 16-row tile of row-major x is ROWB bytes too (16 x 2K)
        A(f"  v_mul_u32_u24 v{vOX}, {2 * K}, v{vr}")
        A(f"  v_lshl_add_u32 v{vOX}, v{vg}, 4, v{vOX}")
        for n, o in enumerate(xrels[1:], 1):
            A(f"  v_add_u32 v{vOX + n}, {o * waves * ROWB}, v{vOX}")
    A(f"  s_mul_i32 s27, s25, {TBm * TILEB}")
    A(f"  v_add_u32 v{vLX}, s27, v{v16}")
    for b in range(1, NBUF):
        A(f"  v_add_u32 v{vLX + b}, {b * SB}, v{vLX}")
    A(f"  s_mul_i32 s27, s26, {NBn * TILEB}")
    A(f"  s_add_u32 s27, s27, {XT * TILEB}")
    A(f"  v_add_u32 v{vLW}, s27, v{v16}")
    for b in range(1, NBUF):
        A(f"  v_add_u32 v{vLW + b}, {b * SB}, v{vLW}")
    A("  // paired stores: lane group g holds 8 columns at 32 (g & 1) + 16 (g >> 1) bytes; row m at 2 N m")
    A(f"  v_and_b32 v{t[0]}, 1, v{vg}")
    A(f"  v_lshlrev_b32 v{vC}, 5, v{t[0]}")
    A(f"  v_lshrrev_b32 v{t[0]}, 1, v{vg}")
    A(f"  v_lshl_add_u32 v{vC}, v{t[0]}, 4, v{vC}")
    A(f"  v_mul_u32_u24 v{t[0]}, {2 * N}, v{vr}")
    A(f"  v_add_u32 v{vC}, v{vC}, v{t[0]}")

    vlog = []                                   # vector memory ops in issue order: (tag, count)
    llog = []                                   # LDS reads in issue order: tag

    def wait_vm(tag):
        idx = max(i for i, (t_, _) in enumerate(vlog) if t_ == tag)        # the tag's last op
        n = sum(n for _, n in vlog[idx + 1:])
        assert n <= 63, n
        return f"  s_waitcnt vmcnt({n})"

    def ds(tag, dst, b, base, off):
        if "lds" in kn:
            return []
        llog.append(tag)
        return [f"  ds_read_b128 v[{dst}:{dst + 3}], v{base + b} offset:{off}"]

    def wait_lgkm(tag):
        if "lds" in kn:
            return []
        idx = max(i for i, t_ in enumerate(llog) if t_ == tag)
        n = len(llog) - 1 - idx
        assert n <= 15
        return [f"  s_waitcnt lgkmcnt({n})"]

    def loads(tile, kk):
        """Step kk of `tile`: L chunks of one load each; the last advances the pointers, or after the tile's last
        step switches them to the next tile."""
        switch = kk == KT - 1
        chunks = []
        for i in range(L):
            o = [f"  // load {i} of K step {kk} -> stage {kk % NBUF}"]
            tt = lt[0][i]
            w_part = tt >= XT
            o.append(f"  s_add_u32 m0, s54, {kk % NBUF * SB + i * waves * TILEB}")
            if i == L - 1 and masked:
                o.append("  s_mov_b64 exec, s[46:47]")
            if "mem" not in kn:
                rel = (tt - (XT if w_part else 0)) // waves
                va = vOX + xrels.index(rel) if (not SHX and not w_part) else vO + offs.index(rel)
                o.append(f"  global_load_lds_dwordx4 v{va}, "
                         f"s[{52 if w_part else 50}:{53 if w_part else 51}]")
            if i == L - 1 and masked:
                o.append("  s_mov_b64 exec, -1")
            if i == L - 1:
                if switch:
                    o += ["  s_mov_b64 s[50:51], s[64:65]               // next tile", "  s_mov_b64 s[52:53], s[66:67]"]
                elif "hot" not in kn:
                    o += [f"  s_add_u32 s50, s50, {TILEB if SHX else 2 * KS}", "  s_addc_u32 s51, s51, 0",
                          f"  s_add_u32 s52, s52, {TILEB}", "  s_addc_u32 s53, s53, 0"]
            vlog.append(((tile, kk), 0 if "mem" in kn else 1))
            chunks.append(o)
        return chunks

    def stores(tile, dropped=False):
        o = []
        for jp in range(0, NBn, 2):
            if not dropped:
                o += [f"  s_add_u32 s30, s28, {16 * jp}",
                      "  s_cmp_lt_u32 s30, s11",
                      f"  s_cselect_b32 s31, s29, {OOR:#x}       // columns past N: dropped"]
            for tb in range(TBm):
                if dropped:
                    o.append(f"  buffer_store_dwordx4 v[{t[8]}:{t[11]}], v{t[12]}, s[40:43], 0 offen")
                else:
                    for h in range(2):
                        acc = 4 * ((jp + h) * TBm + tb)
                        for i in range(4):
                            o.append(f"  v_accvgpr_read_b32 v{t[4 * h + i]}, a{acc + i}")
                    o += [f"  v_cvt_pk_bf16_f32 v{t[8]}, v{t[0]}, v{t[1]}",
                          f"  v_cvt_pk_bf16_f32 v{t[9]}, v{t[2]}, v{t[3]}",
                          f"  v_cvt_pk_bf16_f32 v{t[10]}, v{t[4]}, v{t[5]}",
                          f"  v_cvt_pk_bf16_f32 v{t[11]}, v{t[6]}, v{t[7]}",
                          "  s_nop 1",
                          f"  v_permlane16_swap_b32 v{t[8]}, v{t[10]}",
                          f"  v_permlane16_swap_b32 v{t[9]}, v{t[11]}"]
                    if "epi" not in kn:
                        o.append(f"  buffer_store_dwordx4 v[{t[8]}:{t[11]}], v{vOR + tb}, s[40:43], s31 offen "
                                 f"offset:{32 * jp}")
                vlog.append((("st", tile), 0 if ("epi" in kn and not dropped) else 1))
        return o

    def reads_x(tile, kk):
        o = []
        for tb in range(TBm):
            o += ds(("x", tile, kk), vX + 16 * (kk % 2) + 4 * tb, kk % NBUF, vLX, tb * TILEB)
        return o

    def reads_pair(tile, kk, p):
        g = kk * NP + p
        o = []
        for h in range(2):
            o += ds(("w", tile, kk, p), vW + 8 * (g % 2) + 4 * h, kk % NBUF, vLW, (2 * p + h) * TILEB)
        return o

    def mfmas(kk, p):
        if "mfma" in kn:
            return []
        g = kk * NP + p
        tbs = range(TBm) if p % 2 == 0 else range(TBm - 1, -1, -1)
        o = []
        for tb in tbs:
            for h in range(2):
                j = 2 * p + h
                acc = 4 * (j * TBm + tb)
                cin = "0" if kk == 0 else f"a[{acc}:{acc + 3}]"
                w0, x0 = vW + 8 * (g % 2) + 4 * h, vX + 16 * (kk % 2) + 4 * tb
                o.append(f"  v_mfma_f32_16x16x32_bf16 a[{acc}:{acc + 3}], v[{w0}:{w0 + 3}], v[{x0}:{x0 + 3}], {cin}")
        return o

    def kloop(o, st):
        """K steps st -> the same instruction stream with the longest run of identical U-step chunks as a loop."""
        key = [tuple(x.split("//")[0].rstrip() for x in o[st[k]:st[k + 1]]) for k in range(KT)]
        ck = [tuple(key[k:k + U]) for k in range(KT - U + 1)]
        best = (0, 0)                           # (chunks, first step)
        for s0 in range(KT):
            n = 0
            while s0 + (n + 1) * U <= KT and ck[s0 + n * U] == ck[s0]:
                n += 1
            best = max(best, (n, -s0))
        n, s0 = best[0], -best[1]
        if n < 2:
            return o[st[0]:st[-1]]
        e = s0 + n * U
        return (o[st[0]:st[s0]] + [f"  s_mov_b32 s70, {n}", ".Lk:"] + o[st[s0]:st[s0 + U]]
                + ["  s_sub_u32 s70, s70, 1", "  s_cmp_lg_u32 s70, 0", "  s_cbranch_scc1 .Lk"] + o[st[e]:st[-1]])

    def body(b):
        """One tile (tag b): its K loop, issuing the next tile's (b + 1) first loads and reads, then its epilogue."""
        o = [".Lbody:",
             "  // next tile: + slots, or this one again after the last (its loads are then redundant)",
             f"  s_add_u32 s17, s20, {S}",
             "  s_cmp_lt_u32 s17, s16",
             "  s_cselect_b32 s17, s17, s20",
             "  s_cselect_b32 s18, 1, 0"]
        o += coords("s17", "s33", "s34")
        o += pointers("s33", "s34", 64, 66)
        pending = []
        st = []                                 # K step kk's first line in o
        for kk in range(KT):
            st.append(len(o))
            o.append(f"  // ---- K step {kk}")
            for p in range(NP):
                ops = []
                if p == HP:
                    assert not pending
                    nxt = (b, kk + 1) if kk + 1 < KT else (b + 1, 0)
                    o.append(wait_vm(nxt))
                    o.append(f"  s_barrier                                     // step {kk + 1} landed")
                    s_ = kk + NBUF - 1
                    pending = loads(b, s_) if s_ < KT else loads(b + 1, s_ - KT)
                o += wait_lgkm(("w", b, kk, p))
                if p + 1 < NP:
                    ops += [[x] for x in reads_pair(b, kk, p + 1)]
                else:
                    ops += [[x] for x in (reads_pair(b, kk + 1, 0) if kk + 1 < KT else reads_pair(b + 1, 0, 0))]
                if p == HP:
                    ops += [[x] for x in (reads_x(b, kk + 1) if kk + 1 < KT else reads_x(b + 1, 0))]
                if pending:
                    ops.append(pending.pop(0))
                mf = mfmas(kk, p)
                for i, m in enumerate(mf):
                    o.append(m)
                    if i < len(ops):
                        o += ops[i]
                for op in ops[len(mf):]:
                    o += op
        st.append(len(o))
        if U:
            o = o[:st[0]] + kloop(o, st) + o[st[-1]:]
        for op in pending:                      # the rest of the next tile's step NBUF - 2 before the stores
            o += op
        o.append("  s_nop 7")
        o.append(f"  s_mul_i32 s27, s25, {16 * TBm}")
        o.append("  s_add_u32 s27, s27, s23")
        o.append(f"  v_mov_b32 v{t[3]}, {OOR:#x}")
        for tb in range(TBm):
            o += [f"  v_add_u32 v{t[1]}, s27, v{vr}",
                  f"  v_add_u32 v{t[1]}, {16 * tb}, v{t[1]}",
                  f"  v_cmp_gt_u32 vcc, s10, v{t[1]}",
                  f"  s_mul_i32 s30, s27, {2 * N}",
                  f"  s_add_u32 s30, s30, {16 * tb * 2 * N}",
                  f"  v_add_u32 v{t[2]}, s30, v{vC}",
                  f"  v_cndmask_b32 v{vOR + tb}, v{t[3]}, v{t[2]}, vcc   // rows past M: dropped"]
        o += [f"  s_mul_i32 s28, s26, {16 * NBn}", "  s_add_u32 s28, s28, s24", "  s_lshl_b32 s29, s28, 1"]
        o += stores(b)
        o += ["  s_mov_b32 s20, s17", "  s_mov_b32 s23, s33", "  s_mov_b32 s24, s34", "  s_cmp_eq_u32 s18, 1"]
        if KT <= 128 or U:                      # the body fits a short branch (simm16 dwords)
            o.append("  s_cbranch_scc1 .Lbody")
        else:                                   # long K (o_projs): pc-relative long jump back
            o += ["  s_cbranch_scc0 .Ldone", "  s_getpc_b64 s[68:69]", ".Lpc:",
                  "  s_add_u32 s68, s68, .Lbody-.Lpc", "  s_addc_u32 s69, s69, -1", "  s_setpc_b64 s[68:69]",
                  ".Ldone:"]
        return o

    # prologue: the first NBUF - 1 steps' loads, then dropped stores (the body tail's vm sequence)
    for kk in range(NBUF - 1):
        for ch in loads(1, kk):
            c += ch
    A(f"  v_mov_b32 v{t[12]}, 0x7fff0000                // dropped stores' offset")
    c += stores(1, dropped=True)
    A(wait_vm((1, 0)))
    A("  s_barrier")
    c += reads_x(1, 0)
    c += reads_pair(1, 0, 0)
    body(1)                                     # warm-up: steady-state logs
    b2 = body(2)
    b3 = body(3)
    assert b2 == b3, "body not in steady state"
    c += b2
    if CLK:
        A("  s_cmp_eq_u32 s48, 0")
        A("  s_cbranch_scc0 .Lend")
        A("  s_memtime s[76:77]")
        A("  s_memrealtime s[78:79]")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_sub_u32 s76, s76, s72")
        A("  s_subb_u32 s77, s77, s73")
        A("  s_sub_u32 s78, s78, s74")
        A("  s_subb_u32 s79, s79, s75")
        for i in range(4):
            A(f"  v_mov_b32 v{t[i]}, s{76 + i}")
        A("  s_lshl_b32 s30, s2, 4")
        A(f"  v_mov_b32 v{t[4]}, s30")
        A("  s_mov_b64 exec, 1")
        A(f"  global_store_dwordx4 v{t[4]}, v[{t[0]}:{t[3]}], s[14:15]   // wave 0: shader clocks, 100 MHz ticks")
        A(".Lend:")
    A("  s_endpgm")
    src = kernel_source(name, c, KA, lds=lds, vgprs=vgprs, agprs=agprs, sgprs=80, block=64 * waves)
    return dict(name=name, src=src, knock=kn, GM=GM, CLK=CLK, BM=BM, BN=BN, N=N, Np=Np, K=K, KS=KS, NTN=NTN,
                waves=waves, lds=lds, vgprs=vgprs, agprs=agprs, CTAS=CTAS, SHX=SHX,
                n_instr=sum(1 for x in c if x and not x.strip().startswith(("//", "."))))


class GemmV5:
    def __init__(self, N: int, K: int, **kw):
        self.cfg = gemm_source(N, K, **kw)
        self.k = Kernel(self.cfg["name"], self.cfg["src"], KA)

    def __call__(self, x, wp, y, clk=None) -> None:
        M = x.shape[0]
        c = self.cfg
        assert M % c["BM"] == 0 and (M // c["BM"]) % c["GM"] == 0 and wp.shape[0] == c["Np"], (M, wp.shape)
        assert 2 * M * c["N"] < OOR
        tiles = M // c["BM"] * c["NTN"]
        per = math.ceil(tiles / 8)
        self.k(c["CTAS"], 64 * c["waves"], w=wp, x=x, y=y, M=M, N=c["N"], tiles=tiles, per=per,
               clk=0 if clk is None else clk)
