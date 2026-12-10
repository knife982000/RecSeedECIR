#!/usr/bin/env python3
"""ecir_paper/common/skip.py — the shared "is this output already computed?" check every
script under ecir_paper/ runs before doing any real work, so re-running a script (or
00_run_all.py re-running every script) is always cheap once the tree is fully built.
"""

from __future__ import annotations

from pathlib import Path


def already_done(*expected: Path, force: bool = False) -> bool:
    """True if every path in `expected` already exists (and, for files, is
    non-empty) and `force` was not requested. A script should call this right
    after computing its own output paths and, if it returns True, print why
    it's skipping and return/exit 0 without touching anything else."""
    if force:
        return False
    for p in expected:
        if not p.exists():
            return False
        if p.is_file() and p.stat().st_size == 0:
            return False
    return True


def add_force_arg(ap) -> None:
    ap.add_argument("--force", action="store_true",
                     help="recompute even if the output already exists")
