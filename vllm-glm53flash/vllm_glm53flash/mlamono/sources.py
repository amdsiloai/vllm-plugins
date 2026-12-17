# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This package's kernel sources, in every build's JIT cache key
(`common.plan.key_tuple`): an edit to any `.py` here rebuilds."""

import hashlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def _digest() -> str:
    h = hashlib.sha256()
    for f in sorted(_ROOT.rglob("*.py")):
        h.update(str(f.relative_to(_ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


SOURCES = _digest()
