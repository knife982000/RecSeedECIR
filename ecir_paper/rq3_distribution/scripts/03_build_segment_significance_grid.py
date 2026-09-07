#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/03_build_segment_significance_grid.py — secondary panel
to 01's regret figure: separates "is seed sensitivity statistically detectable in this
segment" from "does it cost performance" (01's regret magnitude can be small even where the
seed effect is highly significant, or vice versa -- these are different lenses on the same
12x3 grid, not redundant).

Reads analysis_per_group/{group}/{segment}/seed_consistency.csv for every (model, dataset,
protocol) group x every segment in config.yaml's `segments`, filters to the primary metric and
--split (default "test"), and computes the fraction of that (group, segment)'s hyperparameter
configs whose Friedman seed-effect test was significant at alpha -- the same statistic
rq1_generality/scripts/05_build_breadth_heatmap.py computes per group, here split further by
user segment.

Output:
  segment_significance_grid.pdf   one grouped-bar chart spanning all 12 groups (unlike 01's
                                   per-dataset segment_regret_{dataset}.pdf box plots: this
                                   figure's y-axis is a bounded [0,1] fraction, not a
                                   wildly different-scale percentage, so a combined chart
                                   stays legible)
  segment_significance.csv        the underlying per-group-per-segment fractions

Usage:
    python3 03_build_segment_significance_grid.py
    python3 03_build_segment_significance_grid.py --config ../../config_test.yaml   # 1 group, quick
    python3 03_build_segment_significance_grid.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _frac_significant(payload: tuple):
    analysis_per_group_dir, group, segment_slug, metric, split = payload
    src = analysis_per_group_dir / group / segment_slug / "seed_consistency.csv"
    if not src.exists():
        return group, segment_slug, float("nan"), 0
    with open(src, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == metric and r["split"] == split]
    if not rows:
        return group, segment_slug, float("nan"), 0
    n_sig = sum(1 for r in rows if r["significant"] == "True")
    return group, segment_slug, n_sig / len(rows), len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--split", default="test", choices=["val", "test"],
                    help="which seed_consistency.csv split to summarize (default: test)")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"03_build_segment_significance_grid.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"03_build_segment_significance_grid.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_significance")
    fig_path = out_dir / "segment_significance_grid.pdf"
    csv_path = out_dir / "segment_significance.csv"
    if skip.already_done(fig_path, csv_path, force=args.force):
        print(f"03_build_segment_significance_grid.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)  # pandas: plot.py (for _stylize_dataset) imports it
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    repo_root = cfg.paths["repo_root"]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from plot import _stylize_dataset

    analysis_per_group_dir = cfg.paths["analysis_per_group_dir"]
    payloads = [(analysis_per_group_dir, cfgmod.group_name(m, d, p), seg, metric, args.split)
                for (m, d, p) in groups for seg in seg_slugs]
    loaded = parallel.run_parallel(_frac_significant, payloads, cfg, use_processes=False,
                                    desc="03_build_segment_significance_grid.py: per-group-segment load")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"group": g, "segment": s, "segment_label": segments[s],
            "frac_significant_friedman": frac, "n_configs": n}
           for g, s, frac, n in loaded]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    by_group_seg = {(g, s): frac for g, s, frac, _n in loaded}
    colors = {"niche": "#D9534F", "diverse": "#5BC0DE", "blockbuster_focused": "#5CB85C"}
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n_groups = len(groups)
    n_seg = len(seg_slugs)
    width = 0.8 / n_seg
    x = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(max(8.0, 0.85 * n_groups), 4.4))
    for si, seg in enumerate(seg_slugs):
        heights = [by_group_seg.get((cfgmod.group_name(m, d, p), seg), float("nan"))
                  for (m, d, p) in groups]
        offset = (si - (n_seg - 1) / 2) * width
        ax.bar(x + offset, heights, width, label=segments[seg],
              color=colors.get(seg, default_colors[si % len(default_colors)]))

    # Stylized short dataset names -- see 01_build_segment_regret_figure.py's
    # identical fix for why (adjacent two-line labels collide on this
    # shared-axis 12-group chart with the raw, longer dataset folder ids).
    labels = [f"{m}\n{_stylize_dataset(d)}" for (m, d, p) in groups]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=0)
    ax.set_xlim(-0.6, n_groups - 0.4)
    # Data is bounded in [0, 1] and several bars reach exactly 1.0, so a
    # legend placed with loc="best" ends up overlapping the tallest bars in
    # whichever corner it picks. Reserve real headroom above the true data
    # range (y-ticks stop at 1.0) for the legend to sit in instead -- same
    # fix as rq1_generality's agreement-bars panels.
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(f"Fraction of configs with\nsignificant Friedman test ({metric}, {args.split})")
    ax.set_title("Statistical detectability of the seed effect, by user popularity segment")
    ax.legend(title="Segment", fontsize=8, title_fontsize=8, loc="upper center",
             bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.3)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"wrote {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
