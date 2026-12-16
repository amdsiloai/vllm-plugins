"""GLM53F_FP8CFG=1: tuned tilings for aiter's Triton GEMMs vLLM runs untuned on gfx950 (same kernels,
outputs bitwise equal to the default configs):
- the dense layers' fp8 blockscale GEMMs (`gemm_a8w8_blockscale`), 2k-16k rows;
- the shared expert's MXFP4 GEMMs (`gemm_afp4wfp4`, K in bytes), 4k-16k rows.

aiter looks the config up per call through `_get_config(M, N, K)` in each wrapper module; this wraps that lookup and
returns the tuned config for the (N, K) in the module's table from the largest M bound <= M, else aiter's own.
"""

MODS = ("aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale", "aiter.ops.triton.gemm.basic.gemm_afp4wfp4")
_BASE = dict(BLOCK_SIZE_K=128, matrix_instr_nonkdim=16, cache_modifier=None, NUM_KSPLIT=1)


def _cfg(bm, bn, gm, nw, ns, wpe, nk=16):
    return dict(_BASE, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, GROUP_SIZE_M=gm, num_warps=nw, num_stages=ns,
                waves_per_eu=wpe, matrix_instr_nonkdim=nk)


# module: {(N, K): [(M lower bound, config)], ascending}
TUNED = {
    MODS[0]: {
        (24576, 4096): [(2048, _cfg(128, 256, 16, 4, 3, 1, 32))],
        (4096, 12288): [(2048, _cfg(128, 256, 4, 4, 3, 1, 32))],
    },
    MODS[1]: {                                     # K in bytes (two fp4 codes each)
        (4096, 2048): [(4096, dict(_cfg(256, 256, 4, 4, 2, 1, 32), BLOCK_SIZE_K=128))],
        (4096, 1024): [(4096, dict(_cfg(256, 256, 4, 4, 2, 1, 32), BLOCK_SIZE_K=128))],
    },
}
stats = {"tuned": 0}


def check_internals(log) -> bool:
    import importlib
    import inspect

    try:
        ok = True
        for mod, fn, call in ((MODS[0], "gemm_a8w8_blockscale", "_get_config(M, N, K, backend=backend)"),
                              (MODS[1], "gemm_afp4wfp4", "_get_config(M, N, K)")):
            m = importlib.import_module(mod)
            # the wrapper's own source (aiter in the 2026-11 vLLM nightlies) or, since aiter routes the call through
            # an inner native function (vLLM 0.35's aiter), the module's
            if not (callable(getattr(m, fn, None)) and callable(getattr(m, "_get_config", None))
                    and call in inspect.getsource(m)):
                log.error("glm53flash: aiter's config lookup in %s changed", mod)
                ok = False
        return ok
    except Exception as e:  # noqa: BLE001
        log.error("glm53flash: fp8 config internals: %s", e)
        return False


def install(log) -> None:
    for mod in MODS:
        _install(mod, log)


def _install(mod, log) -> None:
    import importlib

    m = importlib.import_module(mod)
    orig = m._get_config
    if getattr(orig, "_glm53f", False):
        return
    table = TUNED[mod]

    def _get_config(M, N, K, shuffle=False, backend="triton"):
        rows = None if shuffle or backend != "triton" else table.get((N, K))
        if rows:
            hit = None
            for lo, cfg in rows:
                if M >= lo:
                    hit = cfg
            if hit is not None:
                stats["tuned"] += 1
                if stats["tuned"] == 1:
                    log.info("glm53flash: first tuned GEMM config call M %d N %d K %d", M, N, K)
                return dict(hit), True
        return orig(M, N, K, shuffle, backend=backend)

    _get_config._glm53f = True
    m._get_config = _get_config
    log.info("glm53flash: tuned tilings in %s for %s", mod.rsplit(".", 1)[1], sorted(table))
