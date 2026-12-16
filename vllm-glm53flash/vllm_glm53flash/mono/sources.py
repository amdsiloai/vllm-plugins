# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This package's kernel sources, in every build's JIT cache key
(`common.plan.key_tuple`): an edit to any `.py` here rebuilds."""

import hashlib
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def _digest() -> str:
    h = hashlib.sha256()
    for f in sorted(_ROOT.rglob("*.py")):
        if f.name == "hook.py":  # the vLLM hook: not kernel source
            continue
        h.update(str(f.relative_to(_ROOT)).encode())
        h.update(f.read_bytes())
    # tuning knobs (`knobs.py`) are build parameters too
    h.update(os.environ.get("GLM53F_MONO_KNOBS", "").encode())
    return h.hexdigest()[:16]


SOURCES = _digest()
