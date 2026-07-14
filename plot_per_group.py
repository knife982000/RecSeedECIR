#!/usr/bin/env python3
"""
plot_per_group.py — RecSeed2 figure generation, segmented by user popularity group.

Reads from results/ (raw per-seed CSVs, filtered to one user popularity
segment at a time) and analysis_per_group/ (pre-computed CSVs from
analyze_per_group.py) and writes figures to
figures_per_group/{group}/{niche,diverse,blockbuster_focused}/.

Same figures as plot.py, just restricted to each segment in turn: Niche,
Diverse, Blockbuster-focused (see analyze_user_groups.py /
https://ceur-ws.org/Vol-2440/paper4.pdf).

For every (group, metric), the y-axis range (or color scale, for heatmaps)
of most figure types is computed once across *all* segments and shared, so
e.g. the Niche/Diverse/Blockbuster-focused scatter plots for the same
experiment are visually comparable on the same scale, rather than each
auto-scaling to its own segment's data range. The seed_variability y-axis is
the exception: each segment keeps the same axis *span* (the largest gap
across segments) but centered on its own data, so a segment's values aren't
squeezed against an edge just because another segment has a wider spread.

For each (model, dataset, confname) result group, the matching user
classification is read from user_groups/{dataset}_{confname}.json, computed
on the fly via analyze_user_groups.py if missing. Because of that fallback,
this script must be run inside the recseed.sif container with the same
binds/working directory as analyze_user_groups.py (cwd=/opt/RecBole,
dataset/ bound to /opt/RecBole/dataset).

Each results group's per-seed CSVs are read from disk exactly once (via
analyze.load_group), then filtered to each segment and sliced per metric
in memory — avoiding re-reading the same files per segment/metric.

Usage (inside the container):
    singularity exec --bind "$(pwd)":/proj --bind "$(pwd)/dataset":/opt/RecBole/dataset \\
        --pwd /opt/RecBole recseed.sif python /proj/plot_per_group.py \\
            --results-dir /proj/results --analysis-dir /proj/analysis_per_group \\
            --figures-dir /proj/figures_per_group \\
            --user-groups-dir /proj/user_groups --dataset-conf-dir /proj/dataset_conf
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import analyze
import analyze_per_group
import plot


def seed_means(data: dict, col: str) -> dict:
    """Derive {config: {seed: {'val': float, 'test': float}}} for one metric
    from an already-loaded (and possibly user-filtered) data dict, as
    returned by analyze.load_group / analyze_per_group.filter_data_by_users.
    No disk I/O — operates purely on the DataFrames already in memory."""
    result = {}
    for cname, seeds in data.items():
        seed_vals = {}
        for seed, sd in seeds.items():
            df_t, df_v = sd.get("test"), sd.get("val")
            if df_t is None or df_v is None or col not in df_t.columns or col not in df_v.columns:
                continue
            t, v = df_t[col].dropna(), df_v[col].dropna()
            if t.empty or v.empty:
                continue
            seed_vals[seed] = {"test": float(t.mean()), "val": float(v.mean())}
        if seed_vals:
            result[cname] = seed_vals
    return result


def compute_shared_ranges(seg_data_map: dict, analysis_dir: Path, group: str,
                           col: str, alpha: float) -> dict:
    """Scans every segment's in-memory data and analysis_per_group/ CSVs for
    one metric, returning a dict of shared axis ranges / colour scales to
    pass into plot.fig_* so the same figure type uses the same scale across
    all of this group's segments. Keys present only if data is available."""
    slug = col.replace("@", "at")

    all_val, all_test = [], []
    all_std = []
    all_regret = []
    all_cross_regret = []
    diff_vals, diff_vals_cc = [], []
    logp_vals, logp_vals_cc = [], []
    seg_minmax = {}

    for segment, seg_slug in analyze_per_group.SEGMENT_SLUG.items():
        seg_data = seg_data_map.get(segment)
        if seg_data is None:
            continue
        data = seed_means(seg_data, col)
        if not data:
            continue

        seg_vals = []
        for seeds in data.values():
            v_vals = [sv["val"] for sv in seeds.values()]
            t_vals = [sv["test"] for sv in seeds.values()]
            all_val.extend(v_vals)
            all_test.extend(t_vals)
            seg_vals.extend(v_vals)
            seg_vals.extend(t_vals)
            if len(v_vals) > 1:
                all_std.append(float(np.std(v_vals)))
            if len(t_vals) > 1:
                all_std.append(float(np.std(t_vals)))
        if seg_vals:
            seg_minmax[segment] = (min(seg_vals), max(seg_vals))

        seg_dir = analysis_dir / group / seg_slug

        rg = plot.load_csv(seg_dir / f"regret_{slug}.csv")
        if rg is not None and not rg.empty:
            all_regret.extend(rg["relative_regret_pct"].tolist())

        cr = plot.load_csv(seg_dir / f"cross_regret_{slug}.csv", index_col=None)
        if cr is not None and not cr.empty:
            all_cross_regret.extend(cr["val_val_rel_regret_pct"].tolist())
            all_cross_regret.extend(cr["val_test_rel_regret_pct"].tolist())

        pw = plot.load_csv(seg_dir / f"pairwise_{slug}.csv", index_col=None)
        if pw is not None and not pw.empty:
            diff_vals.extend(pw["val_diff"].tolist())
            diff_vals.extend(pw["test_diff"].tolist())
            sub = pw[["p_val", "p_test"]].dropna()
            if not sub.empty:
                logp_vals.extend(np.log10(sub["p_val"].clip(lower=1e-10)).tolist())
                logp_vals.extend(np.log10(sub["p_test"].clip(lower=1e-10)).tolist())

            cc = pw[pw["conf1"] != pw["conf2"]]
            diff_vals_cc.extend(cc["val_diff"].tolist())
            diff_vals_cc.extend(cc["test_diff"].tolist())
            sub_cc = cc[["p_val", "p_test"]].dropna()
            if not sub_cc.empty:
                logp_vals_cc.extend(np.log10(sub_cc["p_val"].clip(lower=1e-10)).tolist())
                logp_vals_cc.extend(np.log10(sub_cc["p_test"].clip(lower=1e-10)).tolist())

    ranges = {}

    if all_val and all_test:
        lo = min(min(all_val), min(all_test))
        hi = max(max(all_val), max(all_test))
        pad = (hi - lo) * 0.05 if hi > lo else max(abs(hi), 1e-6) * 0.05
        ranges["metric_lim"] = (lo - pad, hi + pad)

    if seg_minmax:
        # Seed-variability y-axis: keep the same span (gap) across segments
        # so they're visually comparable, but center each segment's window
        # on its own data so values aren't squeezed against an edge.
        max_gap = max(mx - mn for mn, mx in seg_minmax.values())
        margin = max_gap * 0.05 if max_gap > 0 else 1e-6
        half = max_gap / 2 + margin
        ranges["seed_var_ylim"] = {
            segment: ((mn + mx) / 2 - half, (mn + mx) / 2 + half)
            for segment, (mn, mx) in seg_minmax.items()
        }

    if all_std:
        hi = max(all_std)
        ranges["std_ylim"] = (0.0, hi * 1.15 if hi > 0 else 1.0)

    if all_regret:
        hi = max(all_regret)
        ranges["regret_ylim"] = (0.0, hi * 1.2 if hi > 0 else 1.0)

    if all_cross_regret:
        hi = max(all_cross_regret)
        ranges["cross_regret_vmax"] = hi if hi > 0 else 1.0

    if diff_vals:
        lo, hi = min(diff_vals), max(diff_vals)
        pad = (hi - lo) * 0.05 if hi > lo else 1e-6
        ranges["pairwise_lim"] = (lo - pad, hi + pad)

    if diff_vals_cc:
        lo, hi = min(diff_vals_cc), max(diff_vals_cc)
        pad = (hi - lo) * 0.05 if hi > lo else 1e-6
        ranges["pairwise_cc_lim"] = (lo - pad, hi + pad)

    if logp_vals:
        ranges["pvalue_lim"] = (min(logp_vals) - 0.2, max(logp_vals) + 0.2)

    if logp_vals_cc:
        ranges["pvalue_cc_lim"] = (min(logp_vals_cc) - 0.2, max(logp_vals_cc) + 0.2)

    return ranges


def run_segment(analysis_dir: Path, seg_data: dict, segment: str, segment_path: str,
                 metrics: list, alpha: float, out: Path, shared_ranges: dict,
                 model: str, dataset: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels_saved = False

    for col in metrics:
        print(f"    Metric: {col}")
        data = seed_means(seg_data, col)
        if not data:
            print(f"      No data, skipping.")
            continue
        n_seeds = max(len(cd) for cd in data.values())

        if not labels_saved:
            plot._save_config_labels(plot._config_labels(list(data.keys())), out)
            labels_saved = True

        r = shared_ranges.get(col, {})
        plot.fig_seed_variability(data, col, out, model, dataset,
                                   ylim=r.get("seed_var_ylim", {}).get(segment))
        plot.fig_val_test_scatter(data, col, out, model, dataset, lim=r.get("metric_lim"))
        plot.fig_val_test_scatter_by_config(data, col, out, model, dataset, lim=r.get("metric_lim"))
        plot.fig_rank_correlation(analysis_dir, segment_path, col, out, model, dataset)
        plot.fig_seed_rank_correlation(analysis_dir, segment_path, col, out, model, dataset)
        plot.fig_regret(analysis_dir, segment_path, col, out, model, dataset, ylim=r.get("regret_ylim"))
        plot.fig_cross_regret(analysis_dir, segment_path, col, out, model, dataset,
                               vmax=r.get("cross_regret_vmax"))
        plot.fig_topk_overlap(analysis_dir, segment_path, col, out, model, dataset)
        plot.fig_comparison_heatmap(analysis_dir, segment_path, col, n_seeds, out, model, dataset)
        plot.fig_cross_split_heatmap(analysis_dir, segment_path, col, out, model, dataset)
        plot.fig_std_summary(data, col, out, model, dataset, ylim=r.get("std_ylim"))
        plot.fig_pairwise_scatter(analysis_dir, segment_path, col, out, model, dataset,
                                   lim=r.get("pairwise_lim"))
        plot.fig_pairwise_scatter_cross_config(analysis_dir, segment_path, col, out, model, dataset,
                                                lim=r.get("pairwise_cc_lim"))
        plot.fig_pairwise_pvalue_scatter(analysis_dir, segment_path, col, alpha, out, model, dataset,
                                          lim=r.get("pvalue_lim"))
        plot.fig_pairwise_pvalue_scatter_cross_config(analysis_dir, segment_path, col, alpha, out,
                                                       model, dataset, lim=r.get("pvalue_cc_lim"))

    print(f"    Saved to: {out}/")


def run_result_group(results_dir: Path, analysis_dir: Path, figures_dir: Path,
                      user_groups_dir: Path, dataset_conf_dir: Path,
                      group: str, metrics: list, alpha: float) -> None:
    print(f"\n{'='*60}")
    print(f"  Figures: {group}")
    print(f"{'='*60}")

    model, dsname, confname = analyze_per_group.parse_group_name(group)

    ug = analyze_per_group.ensure_user_groups(dsname, confname, dataset_conf_dir, user_groups_dir)
    if ug is None:
        return

    data = analyze.load_group(results_dir, group)
    if not data:
        print(f"  No result data found.", file=sys.stderr)
        return

    segment_users = {seg: set() for seg in analyze_per_group.SEGMENT_SLUG}
    for uid, info in ug["users"].items():
        if info["group"] in segment_users:
            segment_users[info["group"]].add(uid)

    seg_data_map = {}
    for segment, slug in analyze_per_group.SEGMENT_SLUG.items():
        user_set = segment_users[segment]
        if not user_set:
            continue
        seg_data = analyze_per_group.filter_data_by_users(data, user_set)
        if seg_data:
            seg_data_map[segment] = seg_data

    print(f"\n  Computing shared scales across {len(seg_data_map)} segment(s) ...")
    shared_ranges = {col: compute_shared_ranges(seg_data_map, analysis_dir, group, col, alpha)
                      for col in metrics}

    for segment, slug in analyze_per_group.SEGMENT_SLUG.items():
        n_users = len(segment_users[segment])
        print(f"\n  -- Segment: {segment} ({n_users} users) --")
        if segment not in seg_data_map:
            print(f"    No users (or no metric rows) in this segment, skipping.")
            continue

        run_segment(analysis_dir, seg_data_map[segment], segment, f"{group}/{slug}",
                    metrics, alpha, figures_dir / group / slug, shared_ranges,
                    model, dsname)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate figures for RecSeed2 analysis, segmented by user popularity group.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results-dir",      default="results",            metavar="DIR")
    ap.add_argument("--analysis-dir",     default="analysis_per_group", metavar="DIR")
    ap.add_argument("--figures-dir",      default="figures_per_group",  metavar="DIR")
    ap.add_argument("--user-groups-dir",  default="user_groups",        metavar="DIR")
    ap.add_argument("--dataset-conf-dir", default="dataset_conf",       metavar="DIR")
    ap.add_argument("--metrics", nargs="+",
                    default=["ndcg@10", "recall@10", "mrr@10", "hit@10", "precision@10"])
    ap.add_argument("--alpha",   type=float, default=0.05,
                    help="Significance threshold used when drawing threshold lines")
    ap.add_argument("--model",   default=None)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    results_dir      = Path(args.results_dir)
    analysis_dir      = Path(args.analysis_dir)
    figures_dir       = Path(args.figures_dir)
    user_groups_dir   = Path(args.user_groups_dir)
    dataset_conf_dir  = Path(args.dataset_conf_dir)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        return 1

    groups = plot.discover_groups(results_dir, args.model or "", args.dataset or "")
    if not groups:
        print("No result groups found.")
        return 0

    print(f"Found {len(groups)} group(s): {groups}")
    for group in groups:
        run_result_group(results_dir, analysis_dir, figures_dir,
                          user_groups_dir, dataset_conf_dir, group, args.metrics, args.alpha)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
