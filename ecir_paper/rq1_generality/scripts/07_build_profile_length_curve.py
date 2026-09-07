#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/07_build_profile_length_curve.py — normalized user
profile-length shape comparison across the three valid datasets, one curve per dataset on
shared axes. Companion to 02_build_popularity_curve.py, same normalization (and same
common/dataset_stats.py-based .inter parsing, in place of the user_item_popularity.py this
repo does not have — see 02's docstring), applied to user profile length (number of training
interactions per user) instead of item popularity.

Within each dataset, user interaction counts (profile lengths) are sorted descending and
linearly rescaled so the user with the longest profile -> 100, the shortest -> 1, everything
else linearly interpolated between. Users are placed on the x-axis by rank alone, evenly
spaced from 1 (longest profile) to 100 (shortest) -- not by count or by user id -- so the
plotted curve is purely the *shape* of the profile-length distribution, independent of how
many users or interactions each dataset has. Both axes are log-scaled; the x-axis rank is
rescaled to [1, 100] (matching the y-axis's own [1, 100] range) specifically so it stays
log-safe (log(0) is undefined, so the axis cannot start at 0). X axis intentionally carries no
tick labels, since tick values would just be user ranks the reader shouldn't read literally.

Always uses config.yaml's coverage.datasets (does not accept config_test.yaml -- plotting 3
datasets is already cheap, so there is no "quick" variant of this script) -- same convention
as 02_build_popularity_curve.py.

Per-dataset loading (the pandas parse of each dataset/{ds}/{ds}.inter) runs across datasets in
parallel via common/parallel.py; the single shared figure is still built on the main process.

Usage:
    python3 07_build_profile_length_curve.py
    python3 07_build_profile_length_curve.py --force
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


def _load_user_counts(payload: tuple):
    """Module-level (picklable) worker: parse one dataset/{ds}/{ds}.inter and
    return (dataset, user_counts). Runs in its own process."""
    _repo_root, dataset_dir, dataset = payload
    from common.dataset_stats import load_counts
    user_counts, _item_counts = load_counts(dataset_dir, dataset)
    return dataset, user_counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load()  # always config.yaml, never config_test.yaml -- see docstring

    datasets = list(dict.fromkeys(cfg.coverage.get("datasets") or []))
    if not datasets:
        raise SystemExit(f"07_build_profile_length_curve.py: coverage.datasets is empty in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "popularity_curve")
    out_path = out_dir / "user_profile_length_normalized.pdf"
    if skip.already_done(out_path, force=args.force):
        print(f"07_build_profile_length_curve.py: already computed, skipping ({out_path})")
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
    loaded = parallel.run_parallel(_load_user_counts, payloads, cfg, use_processes=True,
                                    desc="07_build_profile_length_curve.py: per-dataset parse")
    counts_by_dataset = dict(loaded)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for dataset in datasets:
        label = DATASET_LABELS.get(dataset, dataset)
        user_counts = counts_by_dataset[dataset]
        counts = np.sort(user_counts)[::-1].astype(float)  # descending: longest profile first
        n = len(counts)
        cmin, cmax = counts.min(), counts.max()
        if cmax == cmin:
            normalized = np.full(n, 100.0)
        else:
            normalized = 1.0 + (counts - cmin) / (cmax - cmin) * 99.0
        x = np.linspace(1.0, 100.0, n)  # 1 = longest profile, 100 = shortest
        ax.plot(x, normalized, linewidth=1.2, label=f"{label} (n={n:,} users)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("Users, ranked by profile length (log scale, 1–100, longest → shortest)")
    ax.set_ylabel("Normalized profile length (log scale, 1–100)")
    ax.grid(True, which="both", axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
