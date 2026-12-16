"""Validated stacks: the GLM53F_* defaults a validated serving config gets. The stacks are data (stacks.toml); this
module only finds the serving config and applies the matching stack.

register() calls apply() before it installs anything. vLLM passes a general plugin nothing, so apply() reads the
serving config from vLLM's objects in the calling frames: the VllmConfig the engine core and the workers hold when
they load plugins (or the EngineArgs of the front end). A stack is selected by TP size and MTP on / off only; it is
not selected for DP > 1, other speculative methods or other TP sizes. Everything else is a tunable and never turns a
stack off (MTP depth, batch and sequence limits, context length, prefix caching); an MTP depth other than the
validated one logs a note.

- A matching stack: its flags are set with os.environ.setdefault (an explicit env var wins), logged once a process.
- No matching stack: the plugin runs only the features enabled explicitly, with a warning that the config is not
  validated.
- Another model (its architecture not GLM-5.3-Flash's): "inert", the plugin installs nothing.
- GLM53F_STACK=0: no stack; only the features enabled explicitly run.
- No config found (a process that doesn't serve the model, e.g. the API server's argument parsing): nothing is set;
  the engine core and the workers resolve it themselves (they inherit the engine core's env).
"""

import os
import sys

_TOML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stacks.toml")
_FRAMES = 40                    # how far up the calling frames to look for the serving config
applied = {}                    # what apply() decided in this process (log / tests)


def load(path=_TOML):
    import tomllib

    with open(path, "rb") as f:
        return tomllib.load(f)


def _from_vllm_config(c):
    pc, sc, mc = c.parallel_config, c.speculative_config, c.model_config
    hf = getattr(mc, "hf_config", None) if mc is not None else None
    return {"tp": pc.tensor_parallel_size, "dp": pc.data_parallel_size,
            "spec": getattr(sc, "method", None) if sc is not None else None,
            "depth": getattr(sc, "num_speculative_tokens", None) if sc is not None else None,
            "arch": list(getattr(hf, "architectures", None) or []) or None, "source": "VllmConfig"}


def _from_engine_args(a):
    sc = a.speculative_config
    if sc is not None and not isinstance(sc, dict):
        sc = {"method": getattr(sc, "method", None), "num_speculative_tokens": getattr(sc, "num_speculative_tokens", None)}
    return {"tp": a.tensor_parallel_size, "dp": a.data_parallel_size,
            "spec": sc.get("method") if sc else None, "depth": sc.get("num_speculative_tokens") if sc else None,
            "arch": None, "source": "EngineArgs"}


def find_config():
    """The serving config from the calling frames: a VllmConfig (`vllm_config`, `self.vllm_config`) or a parsed
    EngineArgs (`self`); None if there is none (e.g. the front end's plugin load before argument parsing)."""
    f = sys._getframe(1)
    for _ in range(_FRAMES):
        if f is None:
            break
        loc = f.f_locals
        for c in (loc.get("vllm_config"), getattr(loc.get("self"), "vllm_config", None)):
            if c is not None and type(c).__name__ == "VllmConfig" and getattr(c, "parallel_config", None) is not None:
                return _from_vllm_config(c)
        s = loc.get("self")
        if type(s).__name__ in ("EngineArgs", "AsyncEngineArgs") and isinstance(getattr(s, "tensor_parallel_size", None), int):
            return _from_engine_args(s)
        f = f.f_back
    return None


def _is_mtp(method):
    return method is not None and "mtp" in str(method).lower()


def select(cfg, table):
    """(name, stack) for a serving config, or (None, None)"""
    if cfg["dp"] != 1 or (cfg["spec"] is not None and not _is_mtp(cfg["spec"])):
        return None, None
    for name, s in table["stacks"].items():
        if s["tp"] == cfg["tp"] and s["mtp"] == _is_mtp(cfg["spec"]):
            return name, s
    return None, None


def _describe(cfg):
    spec = "no spec decode" if cfg["spec"] is None else f"{cfg['spec']} depth {cfg['depth']}"
    return f"TP {cfg['tp']}, DP {cfg['dp']}, {spec}"


def apply(log):
    """"inert" (another model: install nothing), "stack" (a validated stack applied), "none" (no stack: explicit
    flags only) or "unknown" (no serving config in this process)"""
    cfg = find_config()
    applied.clear()
    if cfg is None:
        applied["result"] = "unknown"
        return "unknown"
    table = load()
    applied.update(cfg=cfg)
    if cfg["arch"] is not None and not set(cfg["arch"]) & set(table["architectures"]):
        log.info("glm53flash: model architecture %s is not GLM-5.3-Flash's: plugin inactive", cfg["arch"])
        applied["result"] = "inert"
        return "inert"
    if os.environ.get("GLM53F_STACK", "1") == "0":
        log.info("glm53flash: GLM53F_STACK=0: no stack defaults (%s); only features enabled explicitly run",
                 _describe(cfg))
        applied["result"] = "none"
        return "none"
    name, s = select(cfg, table)
    if s is None:
        valid = ", ".join(sorted(table["stacks"]))
        explicit = sorted(k for k in os.environ if k.startswith("GLM53F_") and k not in ("GLM53F_PLUGIN", "GLM53F_STACK"))
        log.warning("glm53flash: %s is NOT a validated configuration of this plugin (validated: %s). The plugin runs "
                    "only the features enabled explicitly (%s); they may be slower than stock vLLM or fail. "
                    "GLM53F_PLUGIN=0 runs stock vLLM.", _describe(cfg), valid, ", ".join(explicit) or "none")
        applied["result"] = "none"
        return "none"
    kept = [k for k in s["env"] if k in os.environ and os.environ[k] != str(s["env"][k])]
    for k, v in s["env"].items():
        os.environ.setdefault(k, str(v))
    log.info("glm53flash: validated stack %s (%s): %d GLM53F defaults set%s", name, _describe(cfg), len(s["env"]),
             f"; explicit env kept for {', '.join(kept)}" if kept else "")
    d = table.get("validated_mtp_depth")
    if s["mtp"] and d is not None and cfg["depth"] is not None and cfg["depth"] != d:
        log.info("glm53flash: stack %s was validated with MTP depth %d; depth %d runs the same stack (not validated "
                 "at this depth)", name, d, cfg["depth"])
    applied.update(result="stack", name=name, kept=kept)
    return "stack"
