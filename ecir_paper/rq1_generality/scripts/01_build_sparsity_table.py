#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/01_build_sparsity_table.py — per-dataset density/sparsity
numbers and cross-dataset significance tests (global chi-square + Holm-corrected pairwise
two-proportion z-tests) as CSVs, restricted to cfg.coverage["datasets"] -- see plan.md §5.1
item 1 and §7 Tier 2.

There is no standalone sparsity.py in THIS repo (it exists only in a separate, non-git sibling
checkout used for earlier exploration) -- the per-dataset parsing/statistics it would have
provided are implemented directly in common/dataset_stats.py (load_sparsity_inputs,
decimal_ratio, two_proportion_ztest) instead of being imported from a copy of that script. This
script still reuses divergence_analysis.py's holm() (repo root, read-only, already
self-contained) for the Holm correction rather than reimplementing that.

Per-dataset loading (the pandas parse of each dataset/{ds}/{ds}.inter, the expensive part) runs
across datasets in parallel via common/parallel.py -- each dataset's file is independent of the
others, only the final cross-dataset tests need all of them collected first.

Usage:
    python3 01_build_sparsity_table.py                          # config.yaml, 3 datasets
    python3 01_build_sparsity_table.py --config ../../config_test.yaml   # 1 dataset, quick
    python3 01_build_sparsity_table.py --force                  # recompute even if present
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _compute_dataset_stats(payload: tuple) -> dict:
    """Module-level (picklable) worker: parse one dataset/{ds}/{ds}.inter and
    return its sparsity stats. Runs in its own process via
    common/parallel.py's run_parallel(use_processes=True)."""
    _repo_root, dataset_dir, dataset, decimals = payload
    from decimal import Decimal
    from common import dataset_stats as ds_stats

    label = ds_stats.DATASET_LABELS.get(dataset, dataset)
    (n_users, n_items, n_rows, n_pairs,
     max_user_interactions, max_item_interactions) = ds_stats.load_sparsity_inputs(
        dataset_dir, dataset)
    n_cells = n_users * n_items
    density = ds_stats.decimal_ratio(n_pairs, n_cells, decimals)
    sparsity_val = Decimal(1) - density
    return {
        "dataset": dataset, "label": label,
        "n_users": n_users, "n_items": n_items,
        "n_rows": n_rows, "n_pairs": n_pairs, "n_cells": n_cells,
        "density": density, "sparsity": sparsity_val,
        "max_user_interactions": max_user_interactions,
        "max_item_interactions": max_item_interactions,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--decimals", type=int, default=20,
                     help="decimal digits of precision for density/sparsity")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)

    datasets = list(dict.fromkeys(cfg.coverage.get("datasets") or []))
    if not datasets:
        raise SystemExit("01_build_sparsity_table.py: coverage.datasets is empty in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "sparsity")
    per_dataset_csv = out_dir / "sparsity_per_dataset.csv"
    pairwise_csv = out_dir / "sparsity_pairwise_tests.csv"
    global_csv = out_dir / "sparsity_global_chi2.csv"

    expected = [per_dataset_csv]
    if len(datasets) >= 2:
        expected += [pairwise_csv, global_csv]
    if skip.already_done(*expected, force=args.force):
        print(f"01_build_sparsity_table.py: already computed, skipping "
              f"({', '.join(str(p) for p in expected)})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)

    repo_root = cfg.paths["repo_root"]
    sys.path.insert(0, str(repo_root))
    import numpy as np
    import itertools
    from common import dataset_stats as ds_stats
    import divergence_analysis as da

    alpha = cfg.thresholds.get("alpha", 0.05)

    payloads = [(repo_root, cfg.paths["dataset_dir"], dataset, args.decimals)
                for dataset in datasets]
    stats = parallel.run_parallel(_compute_dataset_stats, payloads, cfg,
                                   use_processes=True,
                                   desc="01_build_sparsity_table.py: per-dataset parse")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(per_dataset_csv, "w") as f:
        f.write("dataset,label,n_users,n_items,n_rows,n_pairs,n_cells,density,sparsity,"
                 "max_user_interactions,max_item_interactions\n")
        for s in stats:
            f.write(f"{s['dataset']},{s['label']},{s['n_users']},{s['n_items']},"
                    f"{s['n_rows']},{s['n_pairs']},{s['n_cells']},"
                    f"{s['density']:.{args.decimals}f},{s['sparsity']:.{args.decimals}f},"
                    f"{s['max_user_interactions']},{s['max_item_interactions']}\n")
    print(f"wrote {per_dataset_csv}")

    if len(stats) < 2:
        print("01_build_sparsity_table.py: <2 datasets in coverage, skipping "
              "cross-dataset significance tests (expected for config_test.yaml)")
        return 0

    table = np.array([[s["n_pairs"], s["n_cells"] - s["n_pairs"]] for s in stats])
    from scipy import stats as sp_stats
    chi2, p_chi2, dof, _ = sp_stats.chi2_contingency(table)
    with open(global_csv, "w") as f:
        f.write("n_datasets,chi2,dof,p_value,alpha,significant\n")
        f.write(f"{len(stats)},{chi2:.6f},{dof},{p_chi2:.6e},{alpha},"
                f"{p_chi2 < alpha}\n")
    print(f"wrote {global_csv}")

    pairs = list(itertools.combinations(stats, 2))
    results = []
    for a, b in pairs:
        z, p = ds_stats.two_proportion_ztest(a["n_pairs"], a["n_cells"], b["n_pairs"], b["n_cells"])
        results.append({"a": a["dataset"], "b": b["dataset"],
                         "label_a": a["label"], "label_b": b["label"], "z": z, "p": p})
    holm_p = da.holm([r["p"] for r in results])

    with open(pairwise_csv, "w") as f:
        f.write("dataset_a,dataset_b,label_a,label_b,z,p_raw,p_holm,alpha,significant\n")
        for r, p_holm in zip(results, holm_p):
            f.write(f"{r['a']},{r['b']},{r['label_a']},{r['label_b']},"
                    f"{r['z']:.6f},{r['p']:.6e},{p_holm:.6e},{alpha},"
                    f"{p_holm < alpha}\n")
    print(f"wrote {pairwise_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
