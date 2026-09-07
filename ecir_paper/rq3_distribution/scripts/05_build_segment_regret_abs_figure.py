#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/05_build_segment_regret_abs_figure.py — companion to
01_build_segment_regret_figure.py, same figures (per-dataset box+jittered-scatter panels + one
pooled headline box plot) built from the SAME analysis_per_group/{group}/{segment}/
regret_{metric-slug}.csv files, but reading the `absolute_regret` column (raw metric-unit
points, e.g. NDCG points) instead of `relative_regret_pct` (percentage of the oracle's own
score).

Why both: relative regret is what makes cross-group comparison meaningful (Amazon's absolute
NDCG@10 values are ~100x smaller than ML-1M's, see 04_build_segment_best_config_table.py's
per-group best-config table, so a 0.001-point absolute gap is catastrophic on Amazon and
negligible on ML-1M -- the percentage normalizes that away). But relative regret can also
*overstate* a segment's problem when its own oracle score is tiny to begin with (dividing by a
near-zero denominator inflates the percentage even for a small absolute gap) -- absolute regret
is the figure to check that isn't happening, and is the more directly interpretable number for
a reader who wants "how many NDCG points did this cost," not "what fraction of achievable score
was lost."

The actual figure-building code (box+scatter panels, pooled box plot, layout) is shared with
01 via common/regret_plots.py -- this script and 01 differ only in which regret_*.csv column
they read and how the axis is labeled.

Usage:
    python3 05_build_segment_regret_abs_figure.py
    python3 05_build_segment_regret_abs_figure.py --config ../../config_test.yaml   # 1 group, quick
    python3 05_build_segment_regret_abs_figure.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import regret_plots                                 # noqa: E402
from common import skip                                        # noqa: E402


def _load_segment_regrets_abs(payload: tuple):
    """Module-level (picklable) worker: one (group, segment) pair -> list of
    per-seed absolute_regret floats (empty if the file is missing)."""
    analysis_per_group_dir, group, segment_slug, slug = payload
    vals = regret_plots.load_segment_values(analysis_per_group_dir, group, segment_slug,
                                             slug, "absolute_regret")
    return group, segment_slug, vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    slug = metric.replace("@", "at")
    segments = cfg.segments
    if not segments:
        raise SystemExit(f"05_build_segment_regret_abs_figure.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"05_build_segment_regret_abs_figure.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_regret_abs")
    pooled_path = out_dir / "segment_regret_abs_pooled.pdf"
    means_csv = out_dir / "segment_regret_abs_means.csv"
    datasets_in_order = list(dict.fromkeys(d for (_m, d, _p) in groups))
    per_dataset_paths = [out_dir / f"segment_regret_abs_{d}.pdf" for d in datasets_in_order]
    if skip.already_done(pooled_path, means_csv, *per_dataset_paths, force=args.force):
        print(f"05_build_segment_regret_abs_figure.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
    repo_root = cfg.paths["repo_root"]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from plot import _stylize_dataset

    analysis_per_group_dir = cfg.paths["analysis_per_group_dir"]
    seg_slugs = list(segments.keys())
    payloads = [(analysis_per_group_dir, cfgmod.group_name(m, d, p), seg, slug)
                for (m, d, p) in groups for seg in seg_slugs]
    loaded = parallel.run_parallel(_load_segment_regrets_abs, payloads, cfg, use_processes=False,
                                    desc="05_build_segment_regret_abs_figure.py: per-group-segment load")
    by_group_seg = {(g, s): vals for g, s, vals in loaded}

    out_dir.mkdir(parents=True, exist_ok=True)

    regret_plots.write_means_csv(means_csv, groups, by_group_seg, seg_slugs, segments,
                                 cfgmod.group_name, "mean_absolute_regret")
    print(f"wrote {means_csv}")

    written = regret_plots.build_figures(
        groups, datasets_in_order, by_group_seg, seg_slugs, segments, out_dir,
        file_stub="segment_regret_abs",
        panel_y_label=f"Absolute regret, {metric} (points)\n(one point per seed)",
        # Deliberately the exact same title text as 01 (not "...regret
        # (absolute) by...", which is long enough to clip the dataset name
        # at the canvas edge for "Amazon") -- the y-axis label already says
        # "Absolute regret", so the title doesn't need to repeat it, and
        # matching 01's exact, already-width-verified string keeps this
        # figure's width behavior identical rather than re-deriving it.
        panel_title="Cross-seed oracle regret by user popularity segment",
        pooled_y_label=f"Absolute regret, {metric} (points)\n(pooled across all 12 groups x 10 seeds)",
        pooled_title="Pooled seed-induced absolute regret by segment",
        group_name_fn=cfgmod.group_name, stylize_dataset=_stylize_dataset,
    )
    for p in written:
        print(f"wrote {p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
