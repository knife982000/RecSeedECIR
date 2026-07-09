#!/usr/bin/env python3
"""
analyze_per_group.py — RecSeed2 analysis, segmented by user popularity group.

Runs the same statistical analysis as analyze.py (seed consistency, config
comparison matrices, val->test generalisation, rank correlation, oracle
regret, cross-seed regret, top-k overlap, pairwise comparison), but restricted
in turn to each user popularity segment defined by analyze_user_groups.py:
Niche, Diverse, Blockbuster-focused (Abdollahpouri et al., RMSE @ RecSys 2019,
https://ceur-ws.org/Vol-2440/paper4.pdf).

For each (model, dataset, confname) result group under results/, the matching
user classification is read from user_groups/{dataset}_{confname}.json. If
that file does not exist yet, it is computed on the fly by calling into
analyze_user_groups.py's own loading/classification functions (same RecBole
test-split loading) before the analysis proceeds. Because of that fallback,
this script must be run inside the recseed.sif container with the same
binds/working directory as analyze_user_groups.py (cwd=/opt/RecBole,
dataset/ bound to /opt/RecBole/dataset) — see that script's docstring.

Output layout mirrors analyze.py's, with an extra segment level:
    analysis_per_group/{group}/{niche,diverse,blockbuster_focused}/...

Usage (inside the container):
    singularity exec --bind "$(pwd)":/proj --bind "$(pwd)/dataset":/opt/RecBole/dataset \\
        --pwd /opt/RecBole recseed.sif python /proj/analyze_per_group.py \\
            --results-dir /proj/results --analysis-dir /proj/analysis_per_group \\
            --user-groups-dir /proj/user_groups --dataset-conf-dir /proj/dataset_conf
"""

import argparse
import json
import sys
from pathlib import Path

import analyze
import analyze_user_groups

SEGMENT_SLUG = {
    "Niche": "niche",
    "Diverse": "diverse",
    "Blockbuster-focused": "blockbuster_focused",
}


def parse_group_name(name: str) -> tuple:
    """'{model}_{dsname}_{confname}' -> (model, dsname, confname)."""
    model, rest = name.split("_", 1)
    dsname, confname = rest.split("_", 1)
    return model, dsname, confname


def ensure_user_groups(dsname: str, confname: str,
                        dataset_conf_dir: Path, user_groups_dir: Path) -> dict:
    """Load user_groups/{dsname}_{confname}.json, computing it first if missing."""
    out_path = user_groups_dir / f"{dsname}_{confname}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    conf_path = dataset_conf_dir / f"{dsname}_{confname}.yaml"
    if not conf_path.exists():
        print(
            f"  Warning: no user_groups file and no dataset_conf at {conf_path}; "
            f"cannot classify users for {dsname}_{confname}.",
            file=sys.stderr,
        )
        return None

    print(f"  [user_groups] {out_path.name} not found — computing via analyze_user_groups ...")
    user_groups_dir.mkdir(parents=True, exist_ok=True)
    df = analyze_user_groups.load_test_interactions(dsname, conf_path)
    result = analyze_user_groups.classify(df)
    result = {"dataset": dsname, "protocol": confname, "split": "test", **result}
    out_path.write_text(json.dumps(result, indent=2))
    print(f"  [user_groups] wrote {out_path}")
    return result


def filter_data_by_users(data: dict, user_set: set) -> dict:
    """Restrict every val/test DataFrame in `data` (as returned by analyze.load_group)
    to users in `user_set`, dropping seeds left without both splits."""
    filtered = {}
    for cname, seeds in data.items():
        new_seeds = {}
        for seed, sd in seeds.items():
            new_sd = {
                split: sub
                for split, df in sd.items()
                if not (sub := df[df.index.astype(str).isin(user_set)]).empty
            }
            if "val" in new_sd and "test" in new_sd:
                new_seeds[seed] = new_sd
        if new_seeds:
            filtered[cname] = new_seeds
    return filtered


# ── per-segment orchestration (mirrors analyze.run_group's body) ────────────

def analyze_segment(data: dict, out: Path, label: str, metrics: list, alpha: float) -> None:
    configs = sorted(data.keys())
    n_seeds = max(len(cd) for cd in data.values())
    print(f"    Configs: {len(configs)}  |  Max seeds per config: {n_seeds}")

    cols = analyze.get_metric_cols(data, metrics)
    if not cols:
        print(f"    No matching metrics. Skipping.", file=sys.stderr)
        return
    print(f"    Metrics: {cols}")

    out.mkdir(parents=True, exist_ok=True)

    print("    [1/4] Seed consistency (Friedman) ...")
    sc = analyze.analysis_seed_consistency(data, cols, alpha)
    if not sc.empty:
        sc.to_csv(out / "seed_consistency.csv", index=False)
        pivot = sc.pivot_table(index="config", columns=["split", "metric"],
                                values=["chi2_stat", "p_value", "significant"],
                                aggfunc="first")
        pivot.columns = ["_".join(c) for c in pivot.columns]
        tex = analyze._simple_table_to_latex(
            pivot,
            caption=f"Friedman seed-consistency test — {label} ($\\alpha={alpha}$)",
            label=f"tab:seed_consistency_{label}",
        )
        (out / "seed_consistency.tex").write_text(tex)

    for col in cols:
        slug = col.replace("@", "at")
        idx_map = analyze._config_index_map(configs)
        legend = analyze._config_stats_legend(data, col, configs, idx_map)

        print(f"    [2/4] Config comparison matrices ({col}) ...")
        mat = analyze.analysis_comparison_matrices(data, col, alpha)
        for split in ("val", "test"):
            m = mat[split]
            for direction, cnt_key, sig_key in [
                ("row_higher", "count_row_higher", "sig_row_higher"),
                ("col_higher", "count_col_higher", "sig_col_higher"),
            ]:
                stem = f"comparison_{split}_{direction}_{slug}"
                m[cnt_key].to_csv(out / f"{stem}_count.csv")
                m[sig_key].astype(int).to_csv(out / f"{stem}_sig.csv")

                direction_label = (
                    "Row config outperforms Column" if direction == "row_higher"
                    else "Column config outperforms Row"
                )
                tex = analyze._matrix_to_latex(
                    m[cnt_key], m[sig_key],
                    caption=f"{direction_label} ({split.upper()}, metric: {col}) — {label}",
                    label=f"tab:{stem}_{label}",
                    n_seeds=n_seeds,
                    legend=legend,
                )
                (out / f"{stem}.tex").write_text(tex)

        print(f"    [3/4] Val→test generalisation matrix ({col}) ...")
        cs = analyze.analysis_cross_split_matrix(data, col, alpha)
        for key, df in cs.items():
            df.to_csv(out / f"cross_split_{key}_{slug}.csv")

        tex = analyze._cross_split_matrix_to_latex(
            cs["n_val_higher"], cs["n_both_higher"], cs["n_both_sig"],
            caption=f"Val$\\to$test generalisation ({col}) — {label}",
            label=f"tab:cross_split_{slug}_{label}",
            n_seeds=n_seeds,
            legend=legend,
        )
        (out / f"cross_split_{slug}.tex").write_text(tex)

        print(f"    [4/4] Supplementary analyses ({col}) ...")

        rc = analyze.analysis_rank_correlation(data, col)
        if not rc.empty:
            rc.to_csv(out / f"rank_correlation_{slug}.csv", index=False)
            tex = analyze._simple_table_to_latex(
                rc.rename(columns={
                    "spearman_rho": r"$\rho_S$", "p_value": "$p$", "n_configs": "$n$",
                }),
                caption=f"Spearman rank correlation between val and test config rankings ({col}) — {label}",
                label=f"tab:rank_corr_{slug}_{label}",
                index=False,
            )
            (out / f"rank_correlation_{slug}.tex").write_text(tex)

        src = analyze.analysis_seed_rank_correlation(data, col)
        if not src.empty:
            src.to_csv(out / f"seed_rank_correlation_{slug}.csv", index=False)

        rg = analyze.analysis_regret(data, col)
        if not rg.empty:
            rg.to_csv(out / f"regret_{slug}.csv", index=False)
            tex = analyze._simple_table_to_latex(
                rg[["seed", "best_val_config", "val_score",
                    "test_score_chosen", "test_score_oracle",
                    "absolute_regret", "relative_regret_pct"]].rename(columns={
                    "best_val_config": "Chosen config", "val_score": "Val score",
                    "test_score_chosen": "Test (chosen)", "test_score_oracle": "Test (oracle)",
                    "absolute_regret": "Abs. regret", "relative_regret_pct": "Rel. regret (\\%)",
                }),
                caption=f"Oracle regret when selecting by validation ({col}) — {label}",
                label=f"tab:regret_{slug}_{label}",
                index=False,
            )
            (out / f"regret_{slug}.tex").write_text(tex)

        crg = analyze.analysis_cross_regret(data, col)
        if not crg.empty:
            crg.to_csv(out / f"cross_regret_{slug}.csv", index=False)
            summary = crg.groupby(["selection_seed", "eval_seed"]).first()[
                ["chosen_config", "val_val_rel_regret_pct", "val_test_rel_regret_pct"]
            ].rename(columns={
                "chosen_config": "Chosen config",
                "val_val_rel_regret_pct": "Val→Val regret (\\%)",
                "val_test_rel_regret_pct": "Val→Test regret (\\%)",
            })
            tex = analyze._simple_table_to_latex(
                summary,
                caption=(
                    f"Cross-seed regret: config selected by val on $s_{{\\rm sel}}$, "
                    f"evaluated on $s_{{\\rm eval}}$ ({col}) — {label}"
                ),
                label=f"tab:cross_regret_{slug}_{label}",
                index=True,
            )
            (out / f"cross_regret_{slug}.tex").write_text(tex)

        topk = analyze.analysis_topk_overlap(data, col)
        if not topk.empty:
            topk.to_csv(out / f"topk_overlap_{slug}.csv", index=False)
            tex = analyze._simple_table_to_latex(
                topk,
                caption=f"Top-$k$ val/test config-set overlap (fraction) ({col}) — {label}",
                label=f"tab:topk_{slug}_{label}",
                index=False,
            )
            (out / f"topk_overlap_{slug}.tex").write_text(tex)

        print(f"    [+]   Pairwise instance comparison ({col}) ...")
        pw = analyze.analysis_pairwise_comparison(data, col, alpha)
        if not pw.empty:
            pw.to_csv(out / f"pairwise_{slug}.csv", index=False)
            tex = analyze._pairwise_to_latex(
                pw,
                caption=f"Instance-level pairwise comparison: val-significant pairs ({col}) — {label}",
                label=f"tab:pairwise_{slug}_{label}",
                idx_map=idx_map,
                alpha=alpha,
            )
            if tex:
                (out / f"pairwise_{slug}.tex").write_text(tex)

    print(f"    Saved to: {out}/")


def run_result_group(results_dir: Path, analysis_dir: Path,
                      user_groups_dir: Path, dataset_conf_dir: Path,
                      group: str, metrics: list, alpha: float) -> None:
    print(f"\n{'='*64}")
    print(f"  Result group: {group}")
    print(f"{'='*64}")

    model, dsname, confname = parse_group_name(group)

    ug = ensure_user_groups(dsname, confname, dataset_conf_dir, user_groups_dir)
    if ug is None:
        return

    data = analyze.load_group(results_dir, group)
    if not data:
        print(f"  No result data found.", file=sys.stderr)
        return

    segment_users = {seg: set() for seg in SEGMENT_SLUG}
    for uid, info in ug["users"].items():
        if info["group"] in segment_users:
            segment_users[info["group"]].add(uid)

    for segment, slug in SEGMENT_SLUG.items():
        user_set = segment_users[segment]
        print(f"\n  -- Segment: {segment} ({len(user_set)} users) --")
        if not user_set:
            print(f"    No users in this segment, skipping.")
            continue

        seg_data = filter_data_by_users(data, user_set)
        if not seg_data:
            print(f"    No metric rows for this segment, skipping.")
            continue

        analyze_segment(seg_data, analysis_dir / group / slug, f"{group}_{slug}", metrics, alpha)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Analyse RecSeed2 experiment results, segmented by user popularity group.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results-dir",      default="results",            metavar="DIR")
    ap.add_argument("--analysis-dir",     default="analysis_per_group", metavar="DIR")
    ap.add_argument("--user-groups-dir",  default="user_groups",        metavar="DIR")
    ap.add_argument("--dataset-conf-dir", default="dataset_conf",       metavar="DIR")
    ap.add_argument(
        "--metrics", nargs="+", default=["ndcg@10"], metavar="METRIC",
        help="Metrics to analyse, e.g. ndcg@10 recall@10",
    )
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="Significance threshold for all tests")
    ap.add_argument("--model",   default=None, help="Filter to this model name")
    ap.add_argument("--dataset", default=None, help="Filter to this dataset name")
    args = ap.parse_args()

    results_dir     = Path(args.results_dir)
    analysis_dir     = Path(args.analysis_dir)
    user_groups_dir  = Path(args.user_groups_dir)
    dataset_conf_dir = Path(args.dataset_conf_dir)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        return 1

    groups = analyze.discover_groups(results_dir, args.model or "", args.dataset or "")
    if not groups:
        print(f"No result groups found in {results_dir} (model={args.model}, dataset={args.dataset})")
        return 0

    print(f"Found {len(groups)} group(s): {groups}")
    print(f"Metrics: {args.metrics}  |  alpha={args.alpha}")

    for group in groups:
        run_result_group(results_dir, analysis_dir, user_groups_dir, dataset_conf_dir,
                          group, args.metrics, args.alpha)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
