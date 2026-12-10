#!/usr/bin/env python3
"""ecir_paper/common/pyenv.py — dependency dispatch so scripts under ecir_paper/ don't each
reimplement "do I have numpy/pandas/scipy, and if not, how do I get them" logic.

Call `pyenv.ensure(["numpy", "pandas"], cfg)` as the very first thing a script does, before
importing any of the listed third-party modules (importing them earlier defeats the point,
since ensure() may need to mutate sys.path before they're importable). Three tiers, in order:

  1. Already importable (e.g. running inside the Singularity container already, or the host
     has these installed globally) -> return immediately, no-op.
  2. Not importable, but repo-root lib/ (matplotlib/numpy/pandas/seaborn, pip-installed once
     per CLAUDE.md's convention) covers it -> add lib/ to sys.path, return.
  3. Still missing something (this only ever happens for scipy, which lib/ does not carry) ->
     re-exec this exact script inside `recseed.sif`, then exit with the child's return code.
     Never returns in this case.

Tier 3 binds the repo at the SAME absolute path inside the container (`--bind X:X`, not
`X:/proj`), so every path a Config object resolved on the host (all absolute, per
common/config.py) stays valid unchanged inside the container -- no host/container path
translation needed anywhere else in this tree.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path


def _missing(modules: list[str]) -> list[str]:
    missing = []
    for m in modules:
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    return missing


def ensure(modules: list[str], cfg) -> None:
    still = _missing(modules)
    if not still:
        return

    lib_dir = str(cfg.paths.get("lib_dir", cfg.paths["repo_root"] / "lib"))
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    still = _missing(modules)
    if not still:
        return

    if os.environ.get("NEW_PAPER_IN_CONTAINER") == "1":
        raise SystemExit(
            f"pyenv.ensure: still missing {still} even inside the Singularity "
            f"container — this is a real environment problem, not something a "
            f"re-exec can fix.")

    repo_root = cfg.paths["repo_root"]
    image = cfg.binaries["singularity_image"]
    singularity_bin = cfg.binaries.get("singularity_bin", "singularity")
    if not Path(image).exists():
        raise SystemExit(
            f"pyenv.ensure: missing modules {still} and no Singularity image at "
            f"{image} to fall back to. Build/obtain recseed.sif, or install "
            f"{still} natively.")

    # --pwd is the CALLER's cwd, not repo_root: sys.argv[1:] may contain
    # relative paths (e.g. --config ../../config_test.yaml) that must resolve
    # the same way inside the container as they just did outside it. This is
    # safe because we bind repo_root at the same absolute path on both sides,
    # so any cwd underneath repo_root (which callers always are) stays valid.
    script = str(Path(sys.argv[0]).resolve())
    cmd = [
        singularity_bin, "exec",
        "--bind", f"{repo_root}:{repo_root}",
        "--pwd", os.getcwd(),
        "--env", "NEW_PAPER_IN_CONTAINER=1",
        "--env", f"PYTHONPATH={lib_dir}",
        str(image),
        "python3", script,
        *sys.argv[1:],
    ]
    print(f"pyenv: {modules} unavailable natively — re-executing inside "
          f"{Path(image).name} ...", file=sys.stderr)
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
