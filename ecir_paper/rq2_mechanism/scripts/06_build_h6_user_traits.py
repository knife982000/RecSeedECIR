#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/06_build_h6_user_traits.py — H6: is being a "volatile"
user (unstable cross-seed recommendation lists) a property of the USER, or an artifact of one
specific model?

Unlike H1-H3 (repo-root divergence_analysis.py, already computed), there is no precomputed
per-user stability value anywhere in the repo (H3's own CSV only has group-level aggregate
stats, not the per-user values themselves) -- this script reads
results/{group}/{config}/recs_*.csv directly (common/divergence_io.py) and computes each
user's mean pairwise full-list Jaccard (averaged across a group's configs) fresh. See
rq2_mechanism's own README note for why H4-H7 live here rather than being added to the
repo-root script.

Three angles per group (needs user_groups/{dataset}_{protocol}.json -- skipped, with a
warning, if that file is missing):
  1. Spearman: per-user stability vs. training profile size.
  2. Spearman: per-user stability vs. popular-item ratio (both from user_groups JSON).
  3. Kruskal-Wallis: stability across the three Niche/Diverse/Blockbuster-focused segments
     (the same segmentation rq3_distribution/ uses for RQ3) -- if this AND RQ3's own
     segment-level regret gap point the same direction, that's two independent analyses
     converging on the same conclusion, worth stating explicitly in the writeup.
A fourth, cross-group angle runs once after every group finishes: for each dataset, for each
pair of models sharing it, Spearman correlation between the two models' per-user stability on
their common users -- is a user who gets unstable lists from BPR also unstable under BERT4Rec?

Output:
  h6_summary.csv                     one row per (group, statistic): n, value, p_value,
                                      significant (for the two Spearman + the Kruskal-Wallis
                                      rows only -- per-segment medians are in user_stability/)
  h6_summary.tex                      condensed LaTeX table, the two Spearman rows per group
  user_stability/{group}.csv          per-user mean_jaccard (also 07's input, so it isn't
                                      recomputed a third time)
  h6_cross_model.csv                  one row per (dataset, model_a, model_b): n_common_users,
                                      spearman_rho, p_value, significant

Usage:
    python3 06_build_h6_user_traits.py
    python3 06_build_h6_user_traits.py --config ../../config_test.yaml   # 1 group, quick
    python3 06_build_h6_user_traits.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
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


def _per_user_stability(seed_recs: dict, k: int) -> dict:
    """-> {user_id: mean pairwise full-list Jaccard over all seed pairs}."""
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
    (results_dir, user_groups_dir, model, dataset, protocol, segments, k, alpha, min_n) = payload
    import numpy as np
    from scipy import stats as sp_stats

    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    if not gdir.is_dir():
        return group, model, dataset, {}, []

    pooled = defaultdict(list)  # uid -> [stability per config]
    for config in dio.discover_configs(gdir):
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}
        for uid, v in _per_user_stability(seed_recs, k).items():
            pooled[uid].append(v)
        del seed_recs

    stability = {u: float(np.mean(v)) for u, v in pooled.items()}
    if not stability:
        return group, model, dataset, {}, []

    ugroup, upsize, upratio = dio.load_user_groups(user_groups_dir, dataset, protocol, segments)
    rows = []
    if ugroup is None:
        print(f"  [{group}] no user_groups JSON — H6 profile-size/popular-ratio/segment "
              f"tests skipped")
        return group, model, dataset, stability, rows

    uids = [u for u in stability if u in upsize]
    if len(uids) >= min_n:
        st = [stability[u] for u in uids]
        rho, p = dstats.spearman_greater(st, [upsize[u] for u in uids])
        rows.append({"group": group, "model": model, "dataset": dataset,
                    "statistic": "spearman_stability_vs_profile_size",
                    "n": len(uids), "value": rho, "p_value": p,
                    "significant": bool(p == p and p < alpha)})
        rho, p = dstats.spearman_greater(st, [upratio[u] for u in uids])
        rows.append({"group": group, "model": model, "dataset": dataset,
                    "statistic": "spearman_stability_vs_popular_ratio",
                    "n": len(uids), "value": rho, "p_value": p,
                    "significant": bool(p == p and p < alpha)})
        by_g = defaultdict(list)
        for u in uids:
            if ugroup.get(u):
                by_g[ugroup[u]].append(stability[u])
        if len(by_g) >= 2 and all(len(v) >= min_n for v in by_g.values()):
            hstat, p = sp_stats.kruskal(*by_g.values())
            rows.append({"group": group, "model": model, "dataset": dataset,
                        "statistic": "kruskal_stability_across_segments",
                        "n": len(uids), "value": float(hstat), "p_value": float(p),
                        "significant": bool(p == p and p < alpha)})

    return group, model, dataset, stability, rows


def _table_tex(rows: list, alpha: float) -> str:
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    lines = [
        r"% auto-generated by 06_build_h6_user_traits.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H6 (user-trait stability): per-user mean pairwise cross-seed Jaccard "
        r"(full recommendation lists) vs. training profile size and popular-item ratio. "
        r"One-sided Spearman correlation. $^*$ marks $p < %.2f$.}" % alpha,
        r"\label{tab:h6_user_traits}",
        r"\small",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Model & Dataset & $\rho$ (profile size) & $\rho$ (popular ratio) & Kruskal $p$\\",
        r"\midrule",
    ]
    for group_rows in by_group.values():
        by_stat = {r["statistic"]: r for r in group_rows}
        r0 = group_rows[0]
        ps = by_stat.get("spearman_stability_vs_profile_size")
        pr = by_stat.get("spearman_stability_vs_popular_ratio")
        kw = by_stat.get("kruskal_stability_across_segments")
        ps_str = f"{ps['value']:+.3f}" + ("$^*$" if ps and ps["significant"] else "") if ps else "n/a"
        pr_str = f"{pr['value']:+.3f}" + ("$^*$" if pr and pr["significant"] else "") if pr else "n/a"
        kw_str = ("n/a" if kw is None else
                 f"{kw['p_value']:.2e}" + ("$^*$" if kw["significant"] else ""))
        lines.append(f"{r0['model']} & {_stylize_dataset(r0['dataset'])} & {ps_str} & "
                    f"{pr_str} & {kw_str}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    alpha = cfg.thresholds.get("alpha", 0.05)
    min_n = cfg.thresholds.get("min_n", 10)
    k = cfg.k or 10
    segments = cfg.segments
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"06_build_h6_user_traits.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h6_user_traits")
    csv_path = out_dir / "h6_summary.csv"
    tex_path = out_dir / "h6_summary.tex"
    cross_model_path = out_dir / "h6_cross_model.csv"
    if skip.already_done(csv_path, tex_path, cross_model_path, force=args.force):
        print(f"06_build_h6_user_traits.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)

    payloads = [(cfg.paths["results_dir"], cfg.paths["user_groups_dir"], model, dataset,
                protocol, segments, k, alpha, min_n)
               for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="06_build_h6_user_traits.py: per-group raw-recs scan")

    out_dir.mkdir(parents=True, exist_ok=True)
    stab_dir = out_dir / "user_stability"
    stab_dir.mkdir(exist_ok=True)

    rows = []
    stab_by_group = {}
    for group, model, dataset, stability, group_rows in results:
        rows.extend(group_rows)
        if stability:
            stab_by_group[(group, model, dataset)] = stability
            with open(stab_dir / f"{group}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["user_id", "mean_jaccard"])
                w.writerows(sorted(stability.items()))

    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {csv_path}")
        tex_path.write_text(_table_tex(rows, alpha))
        print(f"wrote {tex_path}")
    else:
        csv_path.write_text("")
        tex_path.write_text("")
        print("06_build_h6_user_traits.py: no per-group H6 rows (user_groups JSON missing "
              "everywhere?) — wrote empty placeholders")

    # ---- cross-model: does per-user stability transfer across models? ----
    by_dataset = defaultdict(list)
    for (group, model, dataset) in stab_by_group:
        by_dataset[dataset].append((model, group, dataset))
    cross_rows = []
    for dataset, models in sorted(by_dataset.items()):
        for (ma, ga, da), (mb, gb, db) in itertools.combinations(sorted(models), 2):
            sa = stab_by_group[(ga, ma, da)]
            sb = stab_by_group[(gb, mb, db)]
            common = sorted(set(sa) & set(sb))
            if len(common) < min_n:
                continue
            rho, p = dstats.spearman([sa[u] for u in common], [sb[u] for u in common])
            cross_rows.append({"dataset": dataset, "model_a": ma, "model_b": mb,
                              "n_common_users": len(common), "spearman_rho": rho,
                              "p_value": p, "significant": bool(p == p and p < alpha)})
    if cross_rows:
        with open(cross_model_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cross_rows[0].keys()))
            w.writeheader()
            w.writerows(cross_rows)
    else:
        cross_model_path.write_text("")
    print(f"wrote {cross_model_path} ({len(cross_rows)} model pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
