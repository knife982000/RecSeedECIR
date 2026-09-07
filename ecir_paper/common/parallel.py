#!/usr/bin/env python3
"""ecir_paper/common/parallel.py — shared "run this over N independent items in parallel"
helper. Every script under ecir_paper/{rq1_generality,rq2_mechanism}/scripts/ loops over
groups/datasets that are mutually independent (separate input files, separate output files),
so the loop bodies are safe to parallelize; this is the one place that decides worker count
and surfaces exceptions the same way a sequential loop would (loudly, immediately), instead of
each script reimplementing that.
"""

from __future__ import annotations

import os
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def worker_count(cfg, n_items: int) -> int:
    """cfg.runtime.threads: 0 means nproc (config.yaml's own documented
    convention, shared with canalyze.sh/csim_analyze.sh --threads). Never
    more workers than items."""
    threads = (cfg.runtime.get("threads") or 0) if cfg is not None else 0
    n_cpu = threads if threads > 0 else (os.cpu_count() or 1)
    return max(1, min(n_cpu, n_items))


def run_parallel(fn: Callable[[T], R], items: Sequence[T], cfg,
                  use_processes: bool = False, desc: str = "") -> list[R]:
    """fn(item) for each item in items, run in parallel, returned in the same
    order as `items`. `fn` must be a module-level function (picklable) when
    use_processes=True. Any exception raised by any item propagates
    immediately via .result() -- a partially-failed parallel run fails as
    loudly as a sequential one would, it just doesn't wait for every other
    item to also finish first.

    use_processes=True for CPU-bound work (pandas parsing, matplotlib
    rendering) so it actually gets more cores; False (threads) for I/O-bound
    work (reading/writing small CSVs) where process-spawn overhead would
    dominate N tasks this small.
    """
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [fn(items[0])]

    workers = worker_count(cfg, n)
    executor_cls: type[Executor] = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    results: list[R] = [None] * n  # type: ignore[list-item]
    with executor_cls(max_workers=workers) as ex:
        futures = {ex.submit(fn, item): i for i, item in enumerate(items)}
        for fut in as_completed(futures):
            i = futures[fut]
            results[i] = fut.result()
    if desc:
        print(f"{desc}: {n} items across {workers} workers")
    return results
