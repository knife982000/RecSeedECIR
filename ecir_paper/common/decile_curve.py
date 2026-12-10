#!/usr/bin/env python3
"""ecir_paper/common/decile_curve.py — shared decile-curve figure builder for
rq2_mechanism/scripts/01_build_h1_popularity_persistence.py (frac_shared vs. item-popularity
decile) and 03_build_h3_profile_stability.py (median_jaccard vs. user-profile-size decile).
Both read a divergence_analysis/{group}/h{1,3}_*_decile_*.csv file with one row per
(config, decile in 0-9), and both want the same figure: one panel per dataset, one line per
model, averaging each group's configs together per decile (unweighted mean -- same
"read-and-reduce, plain arithmetic, no new hypothesis test" precedent as
rq1_generality/scripts/05_build_breadth_heatmap.py) since a group can have 3-12 configs and the
decile shape is a property of the group, not any one hyperparameter choice.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

N_DECILES = 10


def load_decile_values(divergence_dir: Path, group: str, filename: str,
                       value_column: str) -> dict:
    """-> {decile_int: [values, one per config that has this decile]}."""
    path = divergence_dir / group / filename
    out = defaultdict(list)
    if not path.exists():
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["config"] == "POOLED":
                continue
            try:
                out[int(r["decile"])].append(float(r[value_column]))
            except (KeyError, ValueError):
                continue
    return out


def build_figure(groups: list, datasets_in_order: list, group_decile_values: dict,
                 out_path: Path, y_label: str, x_label: str, suptitle: str,
                 group_name_fn, stylize_dataset, x_tick_labels: list | None = None) -> None:
    """group_decile_values: {group: {decile_int: [values across configs]}}.
    One combined figure, one subplot per dataset (shared y-axis), one line
    per model -- the mean across that group's configs at each decile, with
    a light fill between the config-level min/max as a cheap spread
    indicator (not a confidence interval -- configs are not a random
    sample, so no such interval is claimed).

    x_tick_labels: optional override for the N_DECILES x-axis tick labels
    (default: the raw 0..9 bin indices) -- e.g. rq2_mechanism's H4 reuses
    this same bin machinery for list position (1..10) rather than a true
    decile, where "0" as a label would be misleading; pass
    [str(i) for i in range(1, 11)] there instead of leaving the native
    0-indexed decile labels in place."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models_in_order = list(dict.fromkeys(m for (m, _d, _p) in groups))
    colors = dict(zip(models_in_order, plt.rcParams["axes.prop_cycle"].by_key()["color"]))

    fig, axes = plt.subplots(1, len(datasets_in_order),
                             figsize=(3.4 * len(datasets_in_order), 3.6), sharey=True)
    if len(datasets_in_order) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets_in_order):
        for model in models_in_order:
            protocol = next((p for (m, d, p) in groups if m == model and d == dataset), None)
            if protocol is None:
                continue
            group = group_name_fn(model, dataset, protocol)
            dec = group_decile_values.get(group, {})
            deciles = sorted(d for d in dec if dec[d])
            if not deciles:
                continue
            means = np.array([np.mean(dec[d]) for d in deciles])
            lo = np.array([np.min(dec[d]) for d in deciles])
            hi = np.array([np.max(dec[d]) for d in deciles])
            color = colors[model]
            ax.plot(deciles, means, marker="o", markersize=3, linewidth=1.4,
                   color=color, label=model)
            ax.fill_between(deciles, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.set_xlim(-0.3, N_DECILES - 0.7)
        ax.set_xticks(range(N_DECILES))
        if x_tick_labels is not None:
            ax.set_xticklabels(x_tick_labels)
        ax.set_xlabel(x_label, fontsize=8)
        ax.set_title(stylize_dataset(dataset), fontsize=10)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=7.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0].set_ylabel(y_label, fontsize=9)
    axes[-1].legend(title="Model", fontsize=7.5, title_fontsize=7.5, loc="best")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)
