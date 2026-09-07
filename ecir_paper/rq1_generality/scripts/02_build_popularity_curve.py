#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/02_build_popularity_curve.py — normalized item-popularity
shape comparison across the three valid datasets, one curve per dataset on shared axes.

There is no standalone user_item_popularity.py in THIS repo (it exists only in a separate,
non-git sibling checkout used for earlier exploration); the .inter-parsing primitive it would
have provided (load_counts) is implemented directly in common/dataset_stats.py instead. This
figure differs from that script's item_popularity_comparison.pdf (relative-share framing,
plan.md §5.1 item 2) in exactly the normalization asked for: within each dataset, item
interaction counts are sorted
descending and linearly rescaled so the most popular item -> 100, the least popular -> 1,
everything else linearly interpolated between (NOT log-count or share-of-interactions). Items
are placed on the x-axis by rank alone, evenly spaced from 1 (most popular) to 100 (least
popular) -- not by count or by item id -- so the plotted curve is purely the *shape* of the
popularity distribution, independent of how many items or interactions each dataset has. Both
axes are log-scaled; the x-axis rank is rescaled to [1, 100] (matching the y-axis's own [1, 100]
range) specifically so it stays log-safe (log(0) is undefined, so the axis cannot start at 0).
X axis intentionally carries no tick labels, since tick values would just be item ranks the
reader shouldn't read literally.

Always uses config.yaml's coverage.datasets (does not accept config_test.yaml -- plotting 3
datasets is already cheap, so there is no "quick" variant of this script).

Per-dataset loading (the pandas parse of each dataset/{ds}/{ds}.inter) runs across datasets in
parallel via common/parallel.py; the single shared figure is still built on the main process.

Usage:
    python3 02_build_popularity_curve.py
    python3 02_build_popularity_curve.py --force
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


def _load_item_counts(payload: tuple):
    """Module-level (picklable) worker: parse one dataset/{ds}/{ds}.inter and
    return (dataset, item_counts). Runs in its own process."""
    _repo_root, dataset_dir, dataset = payload
    from common.dataset_stats import load_counts
    _user_counts, item_counts = load_counts(dataset_dir, dataset)
    return dataset, item_counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load()  # always config.yaml, never config_test.yaml -- see docstring

    datasets = list(dict.fromkeys(cfg.coverage.get("datasets") or []))
    if not datasets:
        raise SystemExit(f"02_build_popularity_curve.py: coverage.datasets is empty in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "popularity_curve")
    out_path = out_dir / "item_popularity_normalized.pdf"
    if skip.already_done(out_path, force=args.force):
        print(f"02_build_popularity_curve.py: already computed, skipping ({out_path})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)

    repo_root = cfg.paths["repo_root"]
    sys.path.insert(0, str(repo_root))
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.dataset_stats import DATASET_LABELS

    out_dir.mkdir(parents=True, exist_ok=True)

    payloads = [(repo_root, cfg.paths["dataset_dir"], dataset) for dataset in datasets]
    loaded = parallel.run_parallel(_load_item_counts, payloads, cfg, use_processes=True,
                                    desc="02_build_popularity_curve.py: per-dataset parse")
    counts_by_dataset = dict(loaded)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for dataset in datasets:
        label = DATASET_LABELS.get(dataset, dataset)
        item_counts = counts_by_dataset[dataset]
        counts = np.sort(item_counts)[::-1].astype(float)  # descending: rank 1 first
        n = len(counts)
        cmin, cmax = counts.min(), counts.max()
        if cmax == cmin:
            normalized = np.full(n, 100.0)
        else:
            normalized = 1.0 + (counts - cmin) / (cmax - cmin) * 99.0
        x = np.linspace(1.0, 100.0, n)  # 1 = most popular item, 100 = least popular
        ax.plot(x, normalized, linewidth=1.2, label=f"{label} (n={n:,} items)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("Items, ranked by popularity (log scale, 1–100, most popular → least popular)")
    ax.set_ylabel("Normalized popularity (log scale, 1–100)")
    ax.grid(True, which="both", axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
