"""GLM53F_FMOE_TUNED=<a.csv>[:<b.csv>]: our tuned aiter fused-MoE tables (configs/ in this package) ahead of aiter's
own list (its tuned_fmoe.csv and model_configs/*tuned_fmoe*.csv, without glm53_fp4_tuned_fmoe.csv: its shapes
duplicate ours and aiter would then rewrite both files), as AITER_CONFIG_FMOE. An explicit AITER_CONFIG_FMOE wins.
Applied in register(), before aiter is imported (aiter.jit.core reads the variable at import)."""

import glob
import importlib.util
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


def apply(log):
    names = os.environ.get("GLM53F_FMOE_TUNED", "")
    if not names or "AITER_CONFIG_FMOE" in os.environ:
        return
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        log.warning("glm53flash: GLM53F_FMOE_TUNED: aiter not found, tuned MoE tables NOT set")
        return
    ad = os.path.join(spec.submodule_search_locations[0], "configs")
    ours = [os.path.join(HERE, n) for n in names.split(":")]
    missing = [p for p in ours if not os.path.isfile(p)]
    if missing:
        log.warning("glm53flash: GLM53F_FMOE_TUNED: %s not in the package, tuned MoE tables NOT set", missing)
        return
    theirs = [os.path.join(ad, "tuned_fmoe.csv")] + sorted(
        p for p in glob.glob(os.path.join(ad, "model_configs", "*tuned_fmoe*.csv"))
        if "untuned" not in os.path.basename(p) and os.path.basename(p) != "glm53_fp4_tuned_fmoe.csv")
    os.environ["AITER_CONFIG_FMOE"] = ":".join(ours + theirs)
    log.info("glm53flash: tuned MoE tables %s ahead of aiter's %d", names, len(theirs))
