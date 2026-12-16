"""GEMM D2: the decode shape with split-K over workgroup pairs. y[M, N] = x[M, K] @ w[N, K].T, M = 128 (8 row blocks),
bf16, fp32 accumulation.

Each workgroup pair splits K, so a workgroup reads half of x (1 MB) instead of all of it:

- 256 workgroups = 128 pairs (c, c + 8: same XCD). Pair p owns the 16-row w blocks p, p + 128, ... (NBW of them,
  the last missing for some pairs); half h of the pair does K steps [h KT / 2, (h + 1) KT / 2).
- Per 32-K step a stage holds 8 x tiles (the row blocks) and NBW w tiles, 1 KB each, loaded direct-to-LDS: wave v
  loads x row block v and w block v (EXEC = 0 where the block is missing). NBUF stages, one barrier per step; wave v
  reads x block v and all w blocks into a double-buffered operand set one step ahead and issues NBW MFMAs (A = w
  block, B = x row block v) into NBW x 4 AGPRs.
- Reduction without waiting: wave v of each half writes its fp32 partial (NBW KB) to a workspace, waits for it
  (vmcnt 0), and increments counter (p, v) atomically. The wave that sees 1 (the second) reads its partner's
  partial, adds it, stores the bf16 result and resets the counter; the first one is done.

x and w tile-major (_common.shuffle with KS 32).
"""


from ..asm import KArgs, Kernel, kernel_source, rsrc

KA = KArgs(("w", "ptr"), ("x", "ptr"), ("y", "ptr"), ("M", "u32"), ("N", "u32"), ("ws", "ptr"), ("cnt", "ptr"),
           ("clk", "ptr"))
KS = 32
OOR = 0x40000000


def gemm_source(N: int, K: int, M: int = 128, CTAS: int = 256, NBUF: int = 5, knock: str = "", CLK: int = 0,
                G: int = 2, SPS: int = 2, SCOPE: str = "sys", RED: str = "cnt", KH0: int = 0) -> dict:
    kn = set(filter(None, knock.split(",")))
    assert kn <= {"mfma", "mem", "red"}, kn
    assert M == 128 and N % 16 == 0 and G == 2
    waves = 8
    MB = M // 16
    TILEB = 1024
    KT = K // KS
    assert KT % G == 0
    KH = KT // G                                # K steps per workgroup
    NB = N // 16
    P = CTAS // G
    NBW = -(-NB // P)
    assert NBW <= waves, "wave v loads w block v"
    T = MB + NBW                                # tiles per K step
    SB = SPS * T * TILEB                        # a stage: SPS K steps
    assert KH % SPS == 0
    KH0 = KH0 or KH                             # RED "sent": half 0 does KH0 K steps, half 1 the rest
    assert RED in ("cnt", "sent") and (RED == "sent" or KH0 == KH)
    assert KH0 % SPS == 0 and (KT - KH0) % SPS == 0
    NSH = [KH0 // SPS, (KT - KH0) // SPS]       # stages of each half
    lds = NBUF * SB
    assert lds <= 160 * 1024 and min(NSH) >= NBUF >= 3, lds
    ROWB = KT * TILEB
    name = f"gemm_bf16_d2_n{N}_k{K}_m{M}_c{CTAS}_s{NBUF}x{SPS}_{SCOPE}_{RED}{KH0}" + ("_k" + "".join(sorted(kn)) if kn else "") + \
        ("_clk" if CLK else "")
    agprs = NBW * 4
    v16 = 1
    vB = 2                                      # LDS read bases per stage: x block v, then w block 0
    vBW = vB + NBUF
    vR = vBW + NBUF                             # operand sets: 2 x (1 x + NBW w) x 4
    per = 4 * (1 + NBW) * SPS
    vT = vR + 2 * per                           # temporaries
    vQ = vT + 16                                # load offsets of K steps q > 0 of a stage: 16 lane + q KB
    vgprs = vQ + SPS - 1
    # partial exchange; the pair shares an XCD, so its L2 is the coherence point. "sys": sc1 stores, sc0 sc1
    # (returning, system scope) atomic, sc1 loads; "l2": plain stores (L1 is write-through), sc0 (returning) atomic,
    # plain loads (the reader never read those lines in this kernel)
    st_b, at_b, ld_b = {"sys": (" sc1", " sc0 sc1", " sc1"), "l2": ("", " sc0", "")}[SCOPE]
    c = []
    A = c.append
    A("  s_load_dwordx8 s[4:11], s[0:1], 0x0           // w, x, y, M, N")
    A("  s_load_dwordx4 s[12:15], s[0:1], 0x20        // ws, cnt")
    if CLK:
        A("  s_load_dwordx2 s[16:17], s[0:1], 0x30        // clk")
        A("  s_memtime s[72:73]")
        A("  s_memrealtime s[74:75]")
    A("  v_readfirstlane_b32 s48, v0")
    A("  s_lshr_b32 s48, s48, 6                        // wave v")
    A(f"  v_and_b32 v{vT}, 63, v0")
    A(f"  v_lshlrev_b32 v{v16}, 4, v{vT}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_lshr_b32 s20, s2, 4")
    A(f"  s_mul_i32 s20, s20, 8")
    A("  s_and_b32 s21, s2, 7")
    A("  s_add_u32 s20, s20, s21                       // pair p = (wg / 16) 8 + wg % 8")
    A("  s_bfe_u32 s21, s2, 0x10003                    // half h = (wg / 8) % 2")
    A(f"  s_mul_i32 s22, s21, {KH0 * TILEB}            // K start of this half in a row block")
    A("  // x: pointer to (row block v, this half's K start); w: (w block p + P v, K start), EXEC if the block exists")
    A(f"  s_mul_i32 s23, s48, {ROWB}")
    A("  s_add_u32 s23, s23, s22")
    A("  s_add_u32 s50, s6, s23")
    A("  s_addc_u32 s51, s7, 0")
    A(f"  s_mul_i32 s24, s48, {P}")
    A("  s_add_u32 s24, s24, s20                       // w block index")
    A(f"  s_cmp_lt_u32 s24, {NB}")
    A("  s_cselect_b32 s25, 1, 0")
    A(f"  s_cmp_lt_u32 s48, {NBW}")
    A("  s_cselect_b32 s26, s25, 0")
    A("  s_cmp_eq_u32 s26, 1")
    A("  s_cselect_b64 s[46:47], -1, 0                 // EXEC of the w load")
    A(f"  s_min_u32 s24, s24, {NB - 1}")
    A(f"  s_mul_i32 s23, s24, {ROWB}")
    A("  s_add_u32 s23, s23, s22")
    A("  s_add_u32 s52, s4, s23")
    A("  s_addc_u32 s53, s5, 0")
    A("  s_lshl_b32 s54, s48, 10                       // LDS: tile v")
    for q in range(1, SPS):
        A(f"  v_add_u32 v{vQ + q - 1}, {q * TILEB}, v{v16}")
    A(f"  v_add_u32 v{vB}, s54, v{v16}                 // x block v")
    A(f"  v_add_u32 v{vBW}, {MB * TILEB}, v{v16}         // w block 0")
    for b in range(1, NBUF):
        A(f"  v_add_u32 v{vB + b}, {b * SB}, v{vB}")
        A(f"  v_add_u32 v{vBW + b}, {b * SB}, v{vBW}")
    vlog = []
    llog = []

    def loads(k):
        b = k % NBUF
        o = [f"  // loads of stage {k} -> buffer {b}"]
        n = 0
        for q in range(SPS):
            # (an instruction offset would move the LDS destination too)
            va = v16 if q == 0 else vQ + q - 1
            o.append(f"  s_add_u32 m0, s54, {b * SB + q * T * TILEB}")
            if "mem" not in kn:
                o.append(f"  global_load_lds_dwordx4 v{va}, s[50:51]")
                n += 1
            o.append(f"  s_add_u32 m0, s54, {b * SB + q * T * TILEB + MB * TILEB}")
            if "mem" not in kn:
                o += ["  s_mov_b64 exec, s[46:47]", f"  global_load_lds_dwordx4 v{va}, s[52:53]",
                      "  s_mov_b64 exec, -1"]
                n += 1
        o += [f"  s_add_u32 s50, s50, {SPS * TILEB}", "  s_addc_u32 s51, s51, 0",
              f"  s_add_u32 s52, s52, {SPS * TILEB}", "  s_addc_u32 s53, s53, 0"]
        vlog.append((k, n))
        return o

    def wait_vm(k):
        idx = next(i for i, (t, _) in enumerate(vlog) if t == k)
        n = sum(n for _, n in vlog[idx + 1:])
        assert n <= 63
        return f"  s_waitcnt vmcnt({n})"

    def reads(k):
        b = k % NBUF
        s_ = vR + per * (k % 2)
        o = []
        for q in range(SPS):
            for i in range(1 + NBW):
                base, off = (vB + b, 0) if i == 0 else (vBW + b, (i - 1) * TILEB)
                off += q * T * TILEB
                r0 = s_ + 4 * (q * (1 + NBW) + i)
                o.append(f"  ds_read_b128 v[{r0}:{r0 + 3}], v{base} offset:{off}")
                llog.append(k)
        return o

    def wait_lgkm(k):
        idx = max(i for i, t in enumerate(llog) if t == k)
        return f"  s_waitcnt lgkmcnt({min(15, len(llog) - 1 - idx)})"

    def main_loop(NSh):
        nonlocal c
        vlog.clear()
        llog.clear()
        for k in range(NBUF - 1):
            c += loads(k)
        A(wait_vm(0))
        A("  s_barrier")
        c += reads(0)
        for k in range(NSh):
            A(f"  // ---- stage {k}")
            if k + 1 < NSh:
                A(wait_vm(k + 1))
                A("  s_barrier")
                if k + NBUF - 1 < NSh:
                    c += loads(k + NBUF - 1)
                c += reads(k + 1)
            A(wait_lgkm(k))
            s_ = vR + per * (k % 2)
            if "mfma" not in kn:
                for q in range(SPS):
                    x0 = s_ + 4 * q * (1 + NBW)
                    for j in range(NBW):
                        cin = "0" if k == 0 and q == 0 else f"a[{4 * j}:{4 * j + 3}]"
                        A(f"  v_mfma_f32_16x16x32_bf16 a[{4 * j}:{4 * j + 3}], v[{x0 + 4 + 4 * j}:{x0 + 7 + 4 * j}], "
                          f"v[{x0}:{x0 + 3}], {cin}")
        A("  s_nop 7")
        A("  s_nop 7")
        A("  s_nop 7")

    SENT = 0x7fbadbad                           # a signaling NaN: no arithmetic result
    if RED == "sent":
        A("  s_mul_i32 s30, s20, " + str(waves * NBW * TILEB))
        A(f"  s_mul_i32 s31, s48, {NBW * TILEB}")
        A("  s_add_u32 s30, s30, s31                       // the pair's partial of wave v: ws + (8 p + v) NBW KB")
        A("  s_add_u32 s32, s12, s30")
        A("  s_addc_u32 s33, s13, 0")
        A("  s_cmp_eq_u32 s21, 0")
        A("  s_cbranch_scc0 .Lh1")
        main_loop(NSH[0])
        A("  // half 0: store the partial and go")
        if "red" not in kn:
            for j in range(NBW):
                A(f"  v_add_u32 v{vT + 4}, {j * TILEB}, v{v16}")
                A(f"  global_store_dwordx4 v{vT + 4}, a[{4 * j}:{4 * j + 3}], s[32:33]{st_b}")
        A("  s_branch .Lend")
        A(".Lh1:")
        main_loop(NSH[1])
        if "red" not in kn:
            A("  // half 1: the partner's partial (sentinel = not yet written), add, store, re-arm the sentinel")
            A(".Lretry:")
            for j in range(NBW):
                A(f"  v_add_u32 v{vT + 3}, {j * TILEB}, v{v16}")
                A(f"  global_load_dwordx4 v[{vR + 4 * j}:{vR + 4 * j + 3}], v{vT + 3}, s[32:33] sc0 sc1")
            A("  s_waitcnt vmcnt(0)")
            A("  s_mov_b64 s[36:37], 0")
            for r in range(4 * NBW):
                A(f"  v_cmp_eq_u32 vcc, {SENT:#x}, v{vR + r}")
                A("  s_or_b64 s[36:37], s[36:37], vcc")
            A("  s_cmp_eq_u64 s[36:37], 0")
            A("  s_cbranch_scc1 .Lok")
            A("  s_sleep 1")
            A("  s_branch .Lretry")
            A(".Lok:")
            for i in range(4):
                A(f"  v_mov_b32 v{vT + 4 + i}, {SENT:#x}")
            for j in range(NBW):
                A(f"  v_add_u32 v{vT + 3}, {j * TILEB}, v{v16}")
                A(f"  global_store_dwordx4 v{vT + 3}, v[{vT + 4}:{vT + 7}], s[32:33]")
            for j in range(NBW):
                for i in range(4):
                    A(f"  v_accvgpr_read_b32 v{vT + 8 + i}, a{4 * j + i}")
                for i in range(4):
                    A(f"  v_add_f32 v{vT + 8 + i}, v{vT + 8 + i}, v{vR + 4 * j + i}")
                A(f"  v_cvt_pk_bf16_f32 v{vT + 12}, v{vT + 8}, v{vT + 9}")
                A(f"  v_cvt_pk_bf16_f32 v{vT + 13}, v{vT + 10}, v{vT + 11}")
                A(f"  s_add_u32 s38, s20, {P * j}")
                A(f"  s_cmp_lt_u32 s38, {NB}")
                A(f"  s_cselect_b32 s39, 0, {OOR:#x}             // a missing block: dropped")
                A("  s_mul_i32 s38, s38, 32")
                A(f"  s_mul_i32 s37, s48, {16 * 2 * N}")
                A("  s_add_u32 s38, s38, s37")
                A("  s_add_u32 s38, s38, s39")
                A(f"  buffer_store_dwordx2 v[{vT + 12}:{vT + 13}], v{vT + 14}, s[40:43], s38 offen")
    else:
        main_loop(NSH[0])
        # ---- reduction over the pair
        A(f"  s_mul_i32 s30, s20, {2 * waves * NBW * TILEB}")
        A(f"  s_mul_i32 s31, s21, {waves * NBW * TILEB}")
        A("  s_add_u32 s30, s30, s31")
        A(f"  s_mul_i32 s31, s48, {NBW * TILEB}")
        A("  s_add_u32 s30, s30, s31                       // my partial: ws + ((2p + h) 8 + v) NBW KB")
        A("  s_add_u32 s32, s12, s30")
        A("  s_addc_u32 s33, s13, 0")
        if "red" not in kn:
            for j in range(NBW):
                A(f"  v_add_u32 v{vT + 4}, {j * TILEB}, v{v16}")
                A(f"  global_store_dwordx4 v{vT + 4}, a[{4 * j}:{4 * j + 3}], s[32:33]{st_b}")
            A("  s_waitcnt vmcnt(0)")
            A("  // counter (p, v): the second arrival reduces")
            A("  s_mul_i32 s34, s20, 8")
            A("  s_add_u32 s34, s34, s48")
            A("  s_lshl_b32 s34, s34, 2")
            A(f"  v_mov_b32 v{vT + 1}, 1")
            A(f"  v_mov_b32 v{vT + 2}, s34")
            A("  s_mov_b64 exec, 1")
            A(f"  global_atomic_add v{vT + 3}, v{vT + 2}, v{vT + 1}, s[14:15]{at_b}")
            A("  s_waitcnt vmcnt(0)")
            A("  s_mov_b64 exec, -1")
            A(f"  v_readfirstlane_b32 s35, v{vT + 3}")
            A("  s_cmp_eq_u32 s35, 1")
            A("  s_cbranch_scc0 .Lend")
            A(f"  v_mov_b32 v{vT + 1}, 0")
            A("  s_mov_b64 exec, 1")
            A(f"  global_store_dword v{vT + 2}, v{vT + 1}, s[14:15] sc0 sc1   // reset the counter")
            A("  s_mov_b64 exec, -1")
            A("  // partner's partial: the other half's region")
            A("  s_xor_b32 s36, s21, 1")
            A(f"  s_mul_i32 s36, s36, {waves * NBW * TILEB}")
            A(f"  s_mul_i32 s37, s21, {waves * NBW * TILEB}")
            A("  s_sub_u32 s32, s32, s37")
            A("  s_subb_u32 s33, s33, 0")
            A("  s_add_u32 s32, s32, s36")
            A("  s_addc_u32 s33, s33, 0")
            for j in range(NBW):                    # all loads first (one wait), into the free operand registers
                A(f"  v_add_u32 v{vT + 3}, {j * TILEB}, v{v16}")
                A(f"  global_load_dwordx4 v[{vR + 4 * j}:{vR + 4 * j + 3}], v{vT + 3}, s[32:33]{ld_b}")
            A("  s_waitcnt vmcnt(0)")
            for j in range(NBW):
                for i in range(4):
                    A(f"  v_accvgpr_read_b32 v{vT + 8 + i}, a{4 * j + i}")
                for i in range(4):
                    A(f"  v_add_f32 v{vT + 8 + i}, v{vT + 8 + i}, v{vR + 4 * j + i}")
                A(f"  v_cvt_pk_bf16_f32 v{vT + 12}, v{vT + 8}, v{vT + 9}")
                A(f"  v_cvt_pk_bf16_f32 v{vT + 13}, v{vT + 10}, v{vT + 11}")
                # block p + P j: n0 = 16 (p + P j); row m = 16 v + lane % 16; n = n0 + 4 (lane / 16)
                A(f"  s_add_u32 s38, s20, {P * j}")
                A(f"  s_cmp_lt_u32 s38, {NB}")
                A(f"  s_cselect_b32 s39, 0, {OOR:#x}             // a missing block: dropped")
                A("  s_mul_i32 s38, s38, 32")
                A(f"  s_mul_i32 s37, s48, {16 * 2 * N}")
                A("  s_add_u32 s38, s38, s37")
                A("  s_add_u32 s38, s38, s39")
                A(f"  buffer_store_dwordx2 v[{vT + 12}:{vT + 13}], v{vT + 14}, s[40:43], s38 offen")
    A(".Lend:")
    if CLK:
        A("  s_cmp_eq_u32 s48, 0")
        A("  s_cbranch_scc0 .Lend2")
        A("  s_memtime s[76:77]")
        A("  s_memrealtime s[78:79]")
        A("  s_waitcnt lgkmcnt(0)")
        A("  s_sub_u32 s76, s76, s72")
        A("  s_subb_u32 s77, s77, s73")
        A("  s_sub_u32 s78, s78, s74")
        A("  s_subb_u32 s79, s79, s75")
        for i in range(4):
            A(f"  v_mov_b32 v{vT + 4 + i}, s{76 + i}")
        A("  s_lshl_b32 s20, s2, 4")
        A(f"  v_mov_b32 v{vT + 8}, s20")
        A("  s_mov_b64 exec, 1")
        A(f"  global_store_dwordx4 v{vT + 8}, v[{vT + 4}:{vT + 7}], s[16:17]")
        A(".Lend2:")
    A("  s_endpgm")
    # setup for the y stores (needs the rsrc and the lane's row offset) goes before the loop
    setup = []
    setup.append("  s_mul_i32 s44, s10, s11")
    setup.append("  s_lshl_b32 s44, s44, 1")
    setup += rsrc(40, 8, nbytes_sgpr=44)
    setup += [f"  v_and_b32 v{vT + 15}, 15, v{vT}",
              f"  v_mul_u32_u24 v{vT + 14}, {2 * N}, v{vT + 15}",
              f"  v_lshrrev_b32 v{vT + 15}, 4, v{vT}",
              f"  v_lshl_add_u32 v{vT + 14}, v{vT + 15}, 3, v{vT + 14}   // row m 2N + 8 (lane / 16)"]
    i0 = c.index("  s_waitcnt lgkmcnt(0)") + 1
    c[i0:i0] = setup
    src = kernel_source(name, c, KA, lds=lds, vgprs=vgprs, agprs=agprs, sgprs=80, block=64 * waves)
    return dict(name=name, src=src, knock=kn, CLK=CLK, N=N, K=K, M=M, CTAS=CTAS, waves=waves, lds=lds,
                vgprs=vgprs, agprs=agprs, ws_bytes=P * 2 * waves * NBW * TILEB, cnt=P * waves,
                n_instr=sum(1 for x in c if x and not x.strip().startswith(("//", "."))))


class GemmD2:
    def __init__(self, N: int, K: int, **kw):
        import torch

        self.cfg = gemm_source(N, K, **kw)
        self.k = Kernel(self.cfg["name"], self.cfg["src"], KA)
        self.ws = torch.full((self.cfg["ws_bytes"] // 4,), 0x7fbadbad, dtype=torch.int32, device="cuda")
        self.cnt = torch.zeros(self.cfg["cnt"], dtype=torch.int32, device="cuda")

    def __call__(self, x, wp, y, clk=None) -> None:
        c = self.cfg
        assert x.shape[0] == c["M"] and wp.shape[0] == c["N"]
        self.k(c["CTAS"], 64 * c["waves"], w=wp, x=x, y=y, M=c["M"], N=c["N"], ws=self.ws, cnt=self.cnt,
               clk=0 if clk is None else clk)
