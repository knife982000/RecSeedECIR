#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/05_build_breadth_heatmap.py — compact one-cell-per-group
summary of the full coverage grid: for every (model, dataset) group, the fraction of
hyperparameter configs with a significant Friedman seed-effect test, and the median relative
cross-seed regret -- plan.md §5.1 item 3c ("a small 4x3 heatmap... colour = fraction of
configs with significant Friedman test, or median relative cross-seed regret").

This is genuinely new aggregation code (unlike 01/03/04, which reuse an existing repo-root
script's functions): it reduces two already-computed per-group CSVs
(analysis/{group}/seed_consistency.csv, analysis/{group}/regret_{metric}.csv) with plain
mean/median -- no new hypothesis test, matching the "read-and-reduce, never recompute a
statistic" discipline the rest of this tree follows.

The CSV needs only the standard library and is always written even if matplotlib somehow
isn't available.

Per-group stats (group_stats(), pure CSV read + arithmetic) run across a thread pool
(common/parallel.py) since each group is an independent pair of small file reads.

Usage:
    python3 05_build_breadth_heatmap.py
    python3 05_build_breadth_heatmap.py --config ../../config_test.yaml   # 1 group, quick
    python3 05_build_breadth_heatmap.py --force
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group_stats(analysis_dir: Path, group: str, metric: str, split: str) -> dict:
    slug = metric.replace("@", "at")

    consistency = _read_csv(analysis_dir / group / "seed_consistency.csv")
    rows = [r for r in consistency if r["metric"] == metric and r["split"] == split]
    n_configs = len(rows)
    frac_significant = (
        sum(1 for r in rows if r["significant"] == "True") / n_configs
        if n_configs else float("nan")
    )

    regret = _read_csv(analysis_dir / group / f"regret_{slug}.csv")
    regrets = [float(r["relative_regret_pct"]) for r in regret]
    median_regret = statistics.median(regrets) if regrets else float("nan")

    return {"n_configs": n_configs, "frac_significant_friedman": frac_significant,
            "median_relative_regret_pct": median_regret}


def _row_for_group(payload: tuple) -> dict:
    analysis_dir, model, dataset, protocol, metric, split = payload
    group = cfgmod.group_name(model, dataset, protocol)
    stats = group_stats(analysis_dir, group, metric, split)
    return {"model": model, "dataset": dataset, "group": group, **stats}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--split", default="test", choices=["val", "test"],
                     help="which seed_consistency.csv split to summarize (default: test)")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"05_build_breadth_heatmap.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "breadth_heatmap")
    csv_path = out_dir / "breadth_heatmap.csv"
    pdf_path = out_dir / "breadth_heatmap.pdf"
    if skip.already_done(csv_path, pdf_path, force=args.force):
        print(f"05_build_breadth_heatmap.py: already computed, skipping ({out_dir})")
        return 0

    analysis_dir = cfg.paths["analysis_dir"]
    payloads = [(analysis_dir, model, dataset, protocol, metric, args.split)
                for model, dataset, protocol in groups]
    rows = parallel.run_parallel(_row_for_group, payloads, cfg, use_processes=False,
                                  desc="05_build_breadth_heatmap.py: per-group stats")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "group", "n_configs",
                                           "frac_significant_friedman",
                                           "median_relative_regret_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    pyenv.ensure(["numpy", "matplotlib"], cfg)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(r["model"] for r in rows))
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    by_group = {(r["model"], r["dataset"]): r for r in rows}

    frac_mat = np.full((len(models), len(datasets)), np.nan)
    regret_mat = np.full((len(models), len(datasets)), np.nan)
    for i, model in enumerate(models):
        for j, dataset in enumerate(datasets):
            r = by_group.get((model, dataset))
            if r is None:
                continue
            frac_mat[i, j] = r["frac_significant_friedman"]
            regret_mat[i, j] = r["median_relative_regret_pct"]

    # No on-figure titles (plan: the paper's caption carries this text) -- the
    # two panels are told apart by their colorbar label instead, the same
    # role an axis label plays.
    fig, axes = plt.subplots(1, 2, figsize=(2.2 * len(datasets) + 2, 1.4 * len(models) + 1.5))
    panels = [
        (axes[0], frac_mat, "Fraction of configs with significant Friedman test", "{:.2f}",
         0.0, 1.0),
        (axes[1], regret_mat, f"Median relative cross-seed regret, {metric} (%)", "{:.1f}",
         None, None),
    ]
    for ax, mat, cbar_label, fmt, vmin, vmax in panels:
        im = ax.imshow(np.ma.masked_invalid(mat), cmap="YlOrRd", vmin=vmin, vmax=vmax,
                        aspect="auto")
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets, rotation=30, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models)
        for i in range(len(models)):
            for j in range(len(datasets)):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=9)

    fig.tight_layout()
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"wrote {pdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
