#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/07_build_segment_crossregret_figure.py — single combined
bar chart: same-seed vs. cross-seed relative regret, per user segment, for every (model,
dataset) group in coverage, grouped by dataset then by model, all in one figure.

Reads segment_crossregret_per_seed.csv (06_build_segment_crossregret_test.py's own
per-eval-seed output: diag_rel_pct / offdiag_rel_pct per (group, segment, eval_seed)) directly
-- nothing here is recomputed, means/SDs are derived here purely for the plot. Restricted to the
three Niche/Diverse/Blockbuster-focused segments (not "General"), matching
01_build_segment_regret_figure.py's own segment_regret_{dataset}.pdf scope.

Differs from segment_regret_{dataset}.pdf (common/regret_plots.py) in the ways requested:
  1. Six bars per (model, dataset) group instead of three: each segment gets a SAME-SEED /
     CROSS-SEED pair (solid fill = same-seed, hatched fill = cross-seed, same color per
     segment) instead of one box of the segment's raw per-seed values. Each bar's height is
     that (group, segment, condition)'s MEAN across its ~10 eval seeds, with an error bar
     (+-1 SD across those same eval seeds) and the individual per-seed values jittered and
     scattered on top -- same information a box+scatter plot shows (center, spread, and the
     raw points), just as a bar+errorbar+scatter instead of a box, to make the six-way
     same-seed/cross-seed comparison per model read as bar-height comparisons.
  2. One combined FIGURE (one PDF file) spanning every dataset in coverage, grouped by
     dataset then by model within each dataset -- but NOT one shared axis: each dataset gets
     its own subplot with its own y-scale, side by side in the same figure. A first version of
     this script used one shared axis and confirmed empirically that Amazon's relative regret
     (up to ~75%) still dwarfs ml-1m/steam's (mostly under 5%) badly enough to flatten the
     latter two to invisible flat lines -- relative regret is normalized per (group, eval seed)
     by that seed's own oracle score, but Amazon's near-zero oracle scores inflate the
     PERCENTAGE itself (not just raw points), so the scale gap survives normalization. This is
     the exact same reason segment_regret_{dataset}.pdf (common/regret_plots.py) uses one PDF
     per dataset rather than one combined chart; per-dataset SUBPLOTS (not per-dataset FILES)
     is the compromise that satisfies "all datasets in one figure, grouped by dataset" without
     losing ml-1m/steam's legibility.

Output:
  segment_crossregret_grouped.pdf   one figure, one subplot per dataset (independent y-scale
                                     per subplot), x = models within that dataset, 6 bars per
                                     model (Niche/Diverse/Blockbuster-focused x
                                     same-seed/cross-seed), y = mean relative regret (%), with
                                     +-1 SD error bars and jittered per-eval-seed scatter points

Usage:
    python3 07_build_segment_crossregret_figure.py
    python3 07_build_segment_crossregret_figure.py --config ../../config_test.yaml   # 1 group, quick
    python3 07_build_segment_crossregret_figure.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from math import trunc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"07_build_segment_crossregret_figure.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"07_build_segment_crossregret_figure.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_crossregret")
    src_path = out_dir / "segment_crossregret_per_seed.csv"
    if not src_path.exists():
        raise SystemExit(f"07_build_segment_crossregret_figure.py: {src_path} does not exist -- "
                          f"run 06_build_segment_crossregret_test.py first")

    out_path = out_dir / "segment_crossregret_grouped.pdf"
    if skip.already_done(out_path, force=args.force):
        print(f"07_build_segment_crossregret_figure.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)  # numpy/pandas: plot.py's own top-level imports
    repo_root = cfg.paths["repo_root"]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from plot import _stylize_dataset

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    with open(src_path, newline="") as f:
        rows = list(csv.DictReader(f))
    by_group_seg = {}
    for r in rows:
        key = (r["group"], r["segment"])
        d = by_group_seg.setdefault(key, {"diag": [], "offdiag": []})
        d["diag"].append(float(r["diag_rel_pct"]))
        d["offdiag"].append(float(r["offdiag_rel_pct"]))

    datasets_in_order = list(dict.fromkeys(d for (_m, d, _p) in groups))
    protocol_by_model_dataset = {(m, d): p for (m, d, p) in groups}
    colors = {"niche": "#D9534F", "diverse": "#5BC0DE", "blockbuster_focused": "#5CB85C"}
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rng = np.random.default_rng(0)

    n_seg = len(seg_slugs)
    bars_per_model = n_seg * 2  # same-seed + cross-seed per segment
    bar_w = 0.8 / bars_per_model
    conditions = [("diag", None, 0.85), ("offdiag", "///", 0.55)]

    models_per_dataset = {d: [m for (m, dd, p) in groups if dd == d] for d in datasets_in_order}
    widths = [max(2.2, 1.35 * len(models_per_dataset[d])) for d in datasets_in_order]
    fig, axes = plt.subplots(1, len(datasets_in_order), figsize=(sum(widths) + 1.2, 4.4),
                             gridspec_kw={"width_ratios": widths})
    if len(datasets_in_order) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets_in_order):
        min_val = 1
        max_val = 0
        
        models_in_dataset = models_per_dataset[dataset]
        x = list(range(len(models_in_dataset)))
        for si, seg in enumerate(seg_slugs):
            color = colors.get(seg, default_colors[si % len(default_colors)])
            for cond_i, (cond_key, hatch, alpha) in enumerate(conditions):
                bar_idx = si * 2 + cond_i
                offset = (bar_idx - (bars_per_model - 1) / 2 + 0.5) * bar_w
                means, sds, xs = [], [], []
                for xi, model in zip(x, models_in_dataset):
                    protocol = protocol_by_model_dataset[(model, dataset)]
                    group = cfgmod.group_name(model, dataset, protocol)
                    vals = by_group_seg.get((group, seg), {}).get(cond_key, [])
                    bx = xi + offset
                    xs.append(bx)
                    if vals:
                        min_val = min(min_val, *vals)
                        max_val = max(max_val, *vals)
                        means.append(float(np.mean(vals)))
                        sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                        jitter = rng.uniform(-bar_w * 0.28, bar_w * 0.28, size=len(vals))
                        ax.scatter(np.full(len(vals), bx) + jitter, vals, s=5, alpha=0.6,
                                  color="black", zorder=4, linewidths=0)
                    else:
                        means.append(float("nan"))
                        sds.append(0.0)
                ax.bar(xs, means, width=bar_w * 0.92, color=color, alpha=alpha, hatch=hatch,
                      edgecolor="black", linewidth=0.3, yerr=sds, capsize=1.5,
                      error_kw=dict(elinewidth=0.6, ecolor="black", alpha=0.8), zorder=2)

        ax.set_xticks(x)
        ax.set_xticklabels(models_in_dataset, fontsize=16)
        ax.set_xlim(-0.6, len(models_in_dataset) - 0.4)
        ax.margins(y=0.08)  # headroom so the tallest bar doesn't touch the top spine
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax.set_title(_stylize_dataset(dataset), fontsize=18, fontweight="bold")
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.set_ylim(min_val, max_val)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0].set_ylabel(f"Relative regret, {metric} (%)", fontsize=17)

    handles = [Patch(facecolor=colors.get(s, "#CCCCCC"), label=segments[s]) for s in seg_slugs] + [
        Patch(facecolor="white", edgecolor="black", alpha=0.85, label="Same-seed"),
        Patch(facecolor="white", edgecolor="black", alpha=0.55, hatch="///", label="Cross-seed"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(handles), fontsize=16, framealpha=0.9, columnspacing=1.5,
              handletextpad=0.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
