#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/01_build_segment_regret_figure.py — headline RQ3
figure: is seed-induced instability spread evenly across users, or do Niche users bear a
disproportionate share of it relative to Blockbuster-focused users?

Reads analysis_per_group/{group}/{segment}/regret_{metric-slug}.csv for every
(model, dataset, protocol) group in coverage x every segment in config.yaml's `segments`
(Niche/Diverse/Blockbuster-focused, Abdollahpouri et al.) -- already computed, 12/12 valid
groups x 3 segments, nothing here is recomputed. Each file has one row per model seed with a
`relative_regret_pct` column (oracle regret, as a percentage of the oracle's own score: how
much test performance is given up by picking the validation-best hyperparameter config instead
of the true test-best one, computed using only that segment's users). Companion script
05_build_segment_regret_abs_figure.py makes the same figures from the same files' absolute
`absolute_regret` column (raw metric-unit points, not a percentage) instead -- see its
docstring for why both are useful; the actual figure-building code is shared between the two
in common/regret_plots.py so neither script duplicates it.

Figures, all using the primary metric (config.yaml's metrics.primary):

1. segment_regret_{dataset}.pdf -- ONE PER DATASET (not one combined 12-group chart): x = the
   dataset's models, each with a box+jittered-scatter triplet (one box per segment) of that
   (model, segment)'s 10 per-seed relative_regret_pct values. Per-dataset was a deliberate
   fix, not the original design: a single chart spanning all 12 groups puts Amazon's 10-70%
   regret on the same y-axis as ML-1M/Steam's <5% regret, so the small-dataset bars round to
   invisible; a single bar per (model, segment) also collapses the 10 seed values to one
   number, hiding exactly the seed-to-seed spread this whole project is about. Box+scatter (not
   a bar) keeps the distribution visible; per-dataset panels keep each dataset's own scale
   legible.
2. segment_regret_pooled.pdf -- one box plot, 3 boxes (one per segment), each pooling every
   individual seed-level relative_regret_pct value across all 12 groups (120 points per
   segment for the full config) -- the one-sentence headline number ("yes, Niche is worse")
   to show before the reader has to parse the per-dataset panels. Kept from the original
   design; still useful as the very first thing to show.

segment_regret_means.csv is also written (the per-dataset figures' underlying
per-group-per-segment means) so 02_build_segment_summary_table.py doesn't need to re-parse the
raw per-seed CSVs. For the real (non-relative) metric values behind these percentages -- e.g.
"regret is 70% of WHAT, exactly" -- see 04_build_segment_best_config_table.py instead.

Usage:
    python3 01_build_segment_regret_figure.py
    python3 01_build_segment_regret_figure.py --config ../../config_test.yaml   # 1 group, quick
    python3 01_build_segment_regret_figure.py --force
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


def _load_segment_regrets(payload: tuple):
    """Module-level (picklable) worker: one (group, segment) pair -> list of
    per-seed relative_regret_pct floats (empty if the file is missing)."""
    analysis_per_group_dir, group, segment_slug, slug = payload
    vals = regret_plots.load_segment_values(analysis_per_group_dir, group, segment_slug,
                                             slug, "relative_regret_pct")
    return group, segment_slug, vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    slug = metric.replace("@", "at")
    segments = cfg.segments  # {slug: display_label}, ordered
    if not segments:
        raise SystemExit(f"01_build_segment_regret_figure.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"01_build_segment_regret_figure.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_regret")
    pooled_path = out_dir / "segment_regret_pooled.pdf"
    means_csv = out_dir / "segment_regret_means.csv"
    datasets_in_order = list(dict.fromkeys(d for (_m, d, _p) in groups))
    per_dataset_paths = [out_dir / f"segment_regret_{d}.pdf" for d in datasets_in_order]
    if skip.already_done(pooled_path, means_csv, *per_dataset_paths, force=args.force):
        print(f"01_build_segment_regret_figure.py: already computed, skipping ({out_dir})")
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
    loaded = parallel.run_parallel(_load_segment_regrets, payloads, cfg, use_processes=False,
                                    desc="01_build_segment_regret_figure.py: per-group-segment load")
    by_group_seg = {(g, s): vals for g, s, vals in loaded}

    out_dir.mkdir(parents=True, exist_ok=True)

    regret_plots.write_means_csv(means_csv, groups, by_group_seg, seg_slugs, segments,
                                 cfgmod.group_name, "mean_relative_regret_pct")
    print(f"wrote {means_csv}")

    written = regret_plots.build_figures(
        groups, datasets_in_order, by_group_seg, seg_slugs, segments, out_dir,
        file_stub="segment_regret",
        panel_y_label=f"Relative regret, {metric} (%)\n(one point per seed)",
        panel_title="Cross-seed oracle regret by user popularity segment",
        pooled_y_label=f"Relative regret, {metric} (%)\n(pooled across all 12 groups x 10 seeds)",
        pooled_title="Pooled seed-induced regret by segment",
        group_name_fn=cfgmod.group_name, stylize_dataset=_stylize_dataset,
    )
    for p in written:
        print(f"wrote {p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
