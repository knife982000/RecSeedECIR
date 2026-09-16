#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/10_build_h8_h9_config_scatter.py — per-hyperparameter-config
diagnostic figure for H8 (08_build_h8_item_audience_stability.py) and H9
(09_build_h9_user_itemset_stability.py).

Both H8 and H9 report a single POOLED correlation per group (mean-per-item/user across a
group's configs, then one Spearman test) -- see those scripts' own docstrings for why that
pooling is the statistically appropriate choice (it avoids the pseudo-replication a naive
concatenate-then-test would introduce). But pooling-then-testing also hides whether the pooled
relationship is a consistent property of the group, or is instead driven by a small number of
outlier hyperparameter configs -- a real risk for the models with the smallest config grids
(BPR: 3 configs; see 07_build_h7_performance_stability.py's own n=3 asymptotic-p-value caveat
for a case where a small config count already bit this project once).

This script is DESCRIPTIVE ONLY, not a new formal hypothesis test: it recomputes H8's and H9's
own per-config statistics (not pooled across configs this time) and renders one scatter figure
per (group, hypothesis) with one panel per hyperparameter config, so the popularity/activity
vs. stability relationship can be visually checked for consistency across a group's whole grid.
Each panel is annotated with that config's own descriptive Spearman rho and n -- these are NOT
Holm-corrected or treated as an additional battery of tests (there is no new alpha-controlled
claim being made here), purely a visual/numeric sanity check alongside the pooled headline
number 08/09 already report.

_config_item_jaccard/_config_user_jaccard below are byte-for-byte copies of 08's/09's own
same-named functions, kept duplicated rather than imported -- per this project's own established
convention (see rq2_mechanism's README note on H4+ not importing from one another or from the
repo-root divergence_analysis.py) that each script is a direct, independently-checkable
translation of its own computation, not a shared-code dependency chain.

Rendering uses a 2-D Gaussian KDE (filled contour), not a raw scatter -- several groups have
items/users numbering in the tens or hundreds of thousands per config (e.g. NeuMF/Amazon-All-
Beauty has 76k+ items pooled), where a plain scatter would be both slow to render and unreadable
from overplotting. `scipy.stats.gaussian_kde` fit+evaluation is O(n_data x n_grid_points), so
panels above KDE_MAX_N points are fit on a fixed-seed random subsample (noted in that panel's own
title, not silently) rather than the full point cloud -- this changes only the density estimate's
smoothness/precision, not which points exist in the underlying per-config CSV.

Output:
  {group}_h8_scatter.pdf     one figure, one panel per hyperparameter config: item log-popularity
                              (x) vs. that config's mean pairwise audience-Jaccard (y), hexbin
                              density, each panel titled with n_items/rho/p
  {group}_h9_scatter.pdf     same, user side: log-activity (x) vs. mean pairwise itemset-Jaccard
                              (y), one panel per config
  h8_per_config/{group}.csv  item_id, config, mean_audience_jaccard, log_popularity -- the raw
                              per-config scatter data behind the H8 figure
  h9_per_config/{group}.csv  user_id, config, mean_list_jaccard, log_activity -- same, H9 side

Usage:
    python3 10_build_h8_h9_config_scatter.py
    python3 10_build_h8_h9_config_scatter.py --config ../../config_test.yaml   # 1 group, quick
    python3 10_build_h8_h9_config_scatter.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import divergence_io as dio                        # noqa: E402
from common import divergence_stats as dstats                  # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


# ---------------------------------------------------------------------------
# Exact copies of 08_build_h8_item_audience_stability.py's / 09's own
# per-config computations -- see module docstring for why duplicated, not
# imported.
# ---------------------------------------------------------------------------

def _config_item_jaccard(seed_recs: dict, k: int) -> dict:
    """{item_id: mean_pairwise_audience_jaccard}, restricted to items with a
    nonempty audience in >=2 seeds (see 08's own docstring for why)."""
    audiences: dict = {}
    for seed, recs in seed_recs.items():
        for uid, items in recs.items():
            for item in items[:k]:
                audiences.setdefault(item, {}).setdefault(seed, set()).add(uid)

    out = {}
    for item, by_seed in audiences.items():
        seeds = sorted(by_seed)
        if len(seeds) < 2:
            continue
        pairs = list(itertools.combinations(seeds, 2))
        vals = [dio.jaccard(by_seed[s1], by_seed[s2]) for s1, s2 in pairs]
        out[item] = sum(vals) / len(vals)
    return out


def _config_user_jaccard(seed_recs: dict, k: int) -> dict:
    """{user_id: mean_pairwise_list_jaccard} -- every user appears in every
    seed's recs file, so no seed-coverage filtering is needed (see 09's own
    docstring)."""
    seeds = sorted(seed_recs)
    common = dio.common_users(seed_recs)
    pairs = list(itertools.combinations(seeds, 2))
    out = {}
    for uid in common:
        lists = {s: set(seed_recs[s][uid][:k]) for s in seeds}
        vals = [dio.jaccard(lists[s1], lists[s2]) for s1, s2 in pairs]
        out[uid] = sum(vals) / len(vals)
    return out


def _process_group(payload: tuple) -> tuple:
    """Returns (group_meta, h8_rows, h9_rows) -- h8_rows/h9_rows are lists of
    per-(config, item|user) dicts, NOT pooled across configs (unlike 08/09
    themselves), so the figure step can facet by config."""
    results_dir, dataset_dir, model, dataset, protocol, k, min_n = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    meta = {"group": group, "model": model, "dataset": dataset}
    if not gdir.is_dir():
        return meta, [], []

    popularity = dio.load_item_popularity(dataset_dir, dataset)
    activity = dio.load_user_activity(dataset_dir, dataset)

    h8_rows, h9_rows = [], []
    for config in dio.discover_configs(gdir):
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}

        for item, jac in _config_item_jaccard(seed_recs, k).items():
            pop = popularity.get(item)
            if not pop:
                continue
            h8_rows.append({"group": group, "config": config, "item_id": item,
                            "mean_audience_jaccard": jac, "log_popularity": math.log10(pop)})

        for uid, jac in _config_user_jaccard(seed_recs, k).items():
            act = activity.get(uid)
            if not act:
                continue
            h9_rows.append({"group": group, "config": config, "user_id": uid,
                            "mean_list_jaccard": jac, "log_activity": math.log10(act)})
        del seed_recs

    return meta, h8_rows, h9_rows


def _per_config_stat(rows: list, y_key: str, x_key: str, min_n: int) -> dict:
    """{config: (xs, ys, n, rho, p)} -- descriptive only, see module docstring."""
    by_config: dict = {}
    for r in rows:
        by_config.setdefault(r["config"], ([], []))
        by_config[r["config"]][0].append(r[x_key])
        by_config[r["config"]][1].append(r[y_key])
    out = {}
    for config, (xs, ys) in by_config.items():
        n = len(xs)
        rho, p = (float("nan"), float("nan"))
        if n >= min_n:
            rho, p = dstats.spearman_greater(xs, ys)
        out[config] = (xs, ys, n, rho, p)
    return out


KDE_MAX_N = 20_000  # points above this get a fixed-seed random subsample before KDE fit+eval
KDE_GRID = 60        # evaluation grid resolution per axis


def _build_scatter_figure(per_config: dict, out_path: Path, x_label: str, y_label: str,
                          suptitle: str) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as sp_stats

    configs = sorted(per_config)
    if not configs:
        return
    n = len(configs)
    ncols = min(4, n)
    nrows = -(-n // ncols)  # ceil

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    rng = np.random.default_rng(0)  # fixed seed: reruns reproduce the same figure

    for ax, config in zip(axes_flat, configs):
        xs, ys, cn, rho, p = per_config[config]
        if cn == 0:
            ax.axis("off")
            continue
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)

        subsampled = cn > KDE_MAX_N
        if subsampled:
            idx = rng.choice(cn, size=KDE_MAX_N, replace=False)
            xs_kde, ys_kde = xs_arr[idx], ys_arr[idx]
        else:
            xs_kde, ys_kde = xs_arr, ys_arr

        x_lo, x_hi = xs_arr.min(), xs_arr.max()
        y_lo, y_hi = ys_arr.min(), ys_arr.max()
        x_pad = 0.05 * (x_hi - x_lo) if x_hi > x_lo else 1.0
        y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
        xx, yy = np.mgrid[x_lo - x_pad:x_hi + x_pad:complex(KDE_GRID),
                          y_lo - y_pad:y_hi + y_pad:complex(KDE_GRID)]

        try:
            kernel = sp_stats.gaussian_kde(np.vstack([xs_kde, ys_kde]))
            density = kernel(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            ax.contourf(xx, yy, density, levels=15, cmap="viridis")
        except np.linalg.LinAlgError:
            # degenerate covariance (near-constant x or y within this config) -- KDE needs a
            # nonsingular covariance matrix; fall back to a plain low-alpha scatter instead.
            ax.scatter(xs_kde, ys_kde, s=2, alpha=0.3, color="steelblue")

        rho_str = "n/a" if rho != rho else f"{rho:+.3f}"
        p_str = "n/a" if p != p else f"{p:.1e}"
        n_str = f"n={cn} (KDE on {KDE_MAX_N})" if subsampled else f"n={cn}"
        ax.set_title(f"{config}\n{n_str}, $\\rho$={rho_str}, p={p_str}", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.supxlabel(x_label, fontsize=9)
    fig.supylabel(y_label, fontsize=9)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


def _write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    min_n = cfg.thresholds.get("min_n", 10)
    k = cfg.k or 10
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"10_build_h8_h9_config_scatter.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h8_h9_config_scatter")
    group_names = [cfgmod.group_name(m, d, p) for (m, d, p) in groups]
    expected = [out_dir / f"{g}_h8_scatter.pdf" for g in group_names] + \
               [out_dir / f"{g}_h9_scatter.pdf" for g in group_names]
    if skip.already_done(*expected, force=args.force):
        print(f"10_build_h8_h9_config_scatter.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy", "matplotlib"], cfg)

    payloads = [(cfg.paths["results_dir"], cfg.paths["dataset_dir"], model, dataset, protocol,
               k, min_n) for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="10_build_h8_h9_config_scatter.py: per-group raw-recs scan")

    out_dir.mkdir(parents=True, exist_ok=True)
    for meta, h8_rows, h9_rows in results:
        group, model, dataset = meta["group"], meta["model"], meta["dataset"]
        if not h8_rows and not h9_rows:
            continue

        _write_csv(out_dir / "h8_per_config" / f"{group}.csv", h8_rows)
        _write_csv(out_dir / "h9_per_config" / f"{group}.csv", h9_rows)

        h8_per_config = _per_config_stat(h8_rows, "mean_audience_jaccard", "log_popularity", min_n)
        _build_scatter_figure(
            h8_per_config, out_dir / f"{group}_h8_scatter.pdf",
            x_label="Item log$_{10}$ training popularity", y_label="Mean audience Jaccard",
            suptitle=f"H8 per-config: {model} / {_stylize_dataset(dataset)}")

        h9_per_config = _per_config_stat(h9_rows, "mean_list_jaccard", "log_activity", min_n)
        _build_scatter_figure(
            h9_per_config, out_dir / f"{group}_h9_scatter.pdf",
            x_label="User log$_{10}$ training interactions", y_label="Mean itemset Jaccard",
            suptitle=f"H9 per-config: {model} / {_stylize_dataset(dataset)}")

        print(f"wrote {group}_h8_scatter.pdf, {group}_h9_scatter.pdf")

    print(f"done: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
