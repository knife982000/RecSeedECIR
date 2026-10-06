#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/10_build_segment_trend_figure.py — single combined bar
chart: Jaccard@k vs. AO@k cross-seed stability, per user segment, for every (model, dataset)
group in coverage, grouped by dataset then by model, all in one figure.

Reads 09_build_segment_trend_tests.py's own paired outputs directly -- h2_jaccard_paired.csv and
h3_ao_paired.csv (model, dataset, seed1, seed2, niche, diverse, blockbuster_focused, one row per
unordered seed pair) -- nothing here is recomputed, means/SDs are derived here purely for the
plot. Same design as 07_build_segment_crossregret_figure.py, with two differences:
  1. Six bars per (model, dataset) group = one JACCARD/AO@k pair (solid vs. hatched fill) per
     segment, instead of same-seed/cross-seed -- there is no same-seed/cross-seed axis for these
     two metrics (a similarity measure between two DIFFERENT seeds' lists has no "same-seed"
     analogue), so the second grouping dimension is which of the two stability metrics a bar
     shows, not which selection condition.
  2. Unlike 07 (where Amazon's regret badly dwarfed ml-1m/steam's, forcing per-dataset y-scales),
     Jaccard@k and AO@k are already both bounded in [0, 1] and empirically land in a similar
     range across all three datasets in this pipeline's own data -- per-dataset SUBPLOTS are
     still used here (matching 07's established pattern, and safest if that assumption ever
     stops holding for a future dataset), but a single shared axis would likely also have been
     legible for this particular pair of metrics.

Output:
  segment_trend_grouped.pdf   one figure, one subplot per dataset (independent y-scale per
                               subplot), x = models within that dataset, 6 bars per model
                               (Niche/Diverse/Blockbuster-focused x Jaccard@k/AO@k), y = mean
                               stability, with +-1 SD error bars and jittered per-seed-pair
                               scatter points

Usage:
    python3 10_build_segment_trend_figure.py
    python3 10_build_segment_trend_figure.py --config ../../config_test.yaml   # 1 group, quick
    python3 10_build_segment_trend_figure.py --force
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
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"10_build_segment_trend_figure.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"10_build_segment_trend_figure.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_trend_tests")
    jacc_path = out_dir / "h2_jaccard_paired.csv"
    ao_path = out_dir / "h3_ao_paired.csv"
    if not jacc_path.exists() or not ao_path.exists():
        raise SystemExit(f"10_build_segment_trend_figure.py: {jacc_path} / {ao_path} do not "
                          f"exist -- run 09_build_segment_trend_tests.py first")

    out_path = out_dir / "segment_trend_grouped.pdf"
    if skip.already_done(out_path, force=args.force):
        print(f"10_build_segment_trend_figure.py: already computed, skipping ({out_dir})")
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

    def _load(path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        by_group_seg: dict = {}
        for r in rows:
            group = cfgmod.group_name(r["model"], r["dataset"],
                                      next(p for (m, d, p) in groups
                                          if m == r["model"] and d == r["dataset"]))
            for seg in seg_slugs:
                by_group_seg.setdefault((group, seg), []).append(float(r[seg]))
        return by_group_seg

    jacc_by_group_seg = _load(jacc_path)
    ao_by_group_seg = _load(ao_path)
    metric_data = {"jaccard": jacc_by_group_seg, "ao10": ao_by_group_seg}

    datasets_in_order = list(dict.fromkeys(d for (_m, d, _p) in groups))
    protocol_by_model_dataset = {(m, d): p for (m, d, p) in groups}
    colors = {"niche": "#D9534F", "diverse": "#5BC0DE", "blockbuster_focused": "#5CB85C"}
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rng = np.random.default_rng(0)

    n_seg = len(seg_slugs)
    bars_per_model = n_seg * 2  # Jaccard@k + AO@k per segment
    bar_w = 0.8 / bars_per_model
    conditions = [("jaccard", None, 0.85), ("ao10", "///", 0.55)]

    models_per_dataset = {d: [m for (m, dd, p) in groups if dd == d] for d in datasets_in_order}
    widths = [max(2.2, 1.35 * len(models_per_dataset[d])) for d in datasets_in_order]
    fig, axes = plt.subplots(1, len(datasets_in_order), figsize=(sum(widths) + 1.2, 4.4),
                             gridspec_kw={"width_ratios": widths})
    if len(datasets_in_order) == 1:
        axes = [axes]

    # min_val = 1
    # max_val = 0
    # for values in jacc_by_group_seg.values():
    #     min_val = min(min_val, *values)
    #     max_val = max(max_val, *values)
    # for values in ao_by_group_seg.values():
    #     min_val = min(min_val, *values)
    #     max_val = max(max_val, *values)
    # min_val = trunc(min_val * 10) / 10
    # max_val = trunc(max_val * 10) / 10 + 0.1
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
                by_group_seg = metric_data[cond_key]
                means, sds, xs = [], [], []
                for xi, model in zip(x, models_in_dataset):
                    protocol = protocol_by_model_dataset[(model, dataset)]
                    group = cfgmod.group_name(model, dataset, protocol)
                    vals = by_group_seg.get((group, seg), [])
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
        ax.margins(y=0.08)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax.set_title(_stylize_dataset(dataset), fontsize=18, fontweight="bold")
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        min_val = trunc(min_val * 100) / 100
        max_val = trunc(max_val * 100) / 100 + 0.01
        ax.set_ylim(min_val, max_val)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axes[0].set_ylabel("Cross-seed stability", fontsize=17)

    handles = [Patch(facecolor=colors.get(s, "#CCCCCC"), label=segments[s]) for s in seg_slugs] + [
        Patch(facecolor="white", edgecolor="black", alpha=0.85, label="Jaccard@k"),
        Patch(facecolor="white", edgecolor="black", alpha=0.55, hatch="///", label="AO@k"),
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
