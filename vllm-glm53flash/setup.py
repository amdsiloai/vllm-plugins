"""The version for pyproject.toml's dynamic "version": <BASE_VERSION>+g<git short sha>[.dirty] when built in a git
checkout (dirty = uncommitted changes in this directory), else <BASE_VERSION>. Also written to
vllm_glm53flash/_version.py (gitignored) for the start-up log line."""

import os
import shutil
import subprocess

from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_VERSION = "0.1.0"


def version():
    git = ["git", "-C", HERE]
    try:
        sha = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip()
    except OSError:                                         # no git
        sha = dirty = ""
    return f"{BASE_VERSION}+g{sha}" + (".dirty" if dirty else "") if sha else BASE_VERSION


VERSION = version()
# pip builds in this directory: setuptools reuses build/lib, so a module deleted from the tree would still install
for d in ("build", "vllm_glm53flash.egg-info"):
    shutil.rmtree(os.path.join(HERE, d), ignore_errors=True)
with open(os.path.join(HERE, "vllm_glm53flash", "_version.py"), "w") as f:
    f.write(f'__version__ = "{VERSION}"\n')
setup(version=VERSION)
