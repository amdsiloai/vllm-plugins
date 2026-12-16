"""Build-time tuning knobs: GLM53F_MONO_KNOBS="NAME=int,..." (in the JIT key through `sources.py`)."""

import os

_K = dict(kv.split("=") for kv in os.environ.get("GLM53F_MONO_KNOBS", "").split(",") if "=" in kv)


def knob(name: str, default: int) -> int:
    return int(_K.get(name, default))
