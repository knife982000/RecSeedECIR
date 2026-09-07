#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/09_build_h9_user_itemset_stability.py — H9: the mirror
image of H8, item and user roles swapped. For user u, build u's per-seed *itemset* -- the top-k
recommendation list treated as a set -- and measure the average pairwise Jaccard similarity of
that itemset across seeds. Correlate (one-sided Spearman, expect rho > 0) that per-user
list-stability against the user's raw training-interaction count (log10) via
common/divergence_io.py:load_user_activity() (reimplementing repo-root
divergence_analysis.py's load_user_counts() rather than importing it, per this module's own
convention).

This is deliberately structured to mirror 08_build_h8_item_audience_stability.py exactly
(per-config pairwise-Jaccard, pooled across a group's configs by per-item/per-user averaging,
then one group-level Spearman test) so the two hypotheses are directly comparable. It is also,
by construction, close to what H3 (03_build_h3_profile_stability.py, "mean" aggregation) and
H6's per-user stability already measure -- unlike those, though, this script (a) is derived
fresh from raw results/ data rather than reading a precomputed divergence_analysis/ CSV, and
(b) correlates against a user's raw .inter interaction count rather than H3's own count source
or H6's user_groups.json profile_size field. Kept as its own script, not merged into H3/H6,
specifically so it and H8 form a directly parallel item/user pair built the same way.

Reads results/{group}/{config}/recs_*.csv directly (common/divergence_io.py) -- no ground truth
needed, since this is about list overlap, not relevance.

Output:
  h9_summary.csv           one row per group: n_users, spearman_rho, p_spearman, significant
  h9_summary.tex            condensed LaTeX table, same rows
  h9_per_user/{group}.csv   user_id, mean_list_jaccard, log_activity -- the scatter data behind
                            the correlation, for a paper figure if wanted later

Usage:
    python3 09_build_h9_user_itemset_stability.py
    python3 09_build_h9_user_itemset_stability.py --config ../../config_test.yaml   # 1 group, quick
    python3 09_build_h9_user_itemset_stability.py --force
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


def _config_user_jaccard(seed_recs: dict, k: int) -> dict:
    """{user_id: mean_pairwise_list_jaccard} over the seeds' common users -- unlike H8's
    item side, every user appears in every seed's recs file (recs are written per-seed for
    the whole test/val split, not conditionally), so there is no seed-coverage filtering to
    do here; dio.common_users() is used only for robustness against a partial/corrupt file."""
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
    results_dir, dataset_dir, model, dataset, protocol, k, alpha, min_n = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    summary_row = {"group": group, "model": model, "dataset": dataset,
                   "n_users": 0, "spearman_rho": float("nan"),
                   "p_spearman": float("nan"), "significant": False}
    if not gdir.is_dir():
        return summary_row, []

    pooled: dict = {}
    counts: dict = {}
    for config in dio.discover_configs(gdir):
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}
        for uid, val in _config_user_jaccard(seed_recs, k).items():
            pooled[uid] = pooled.get(uid, 0.0) + val
            counts[uid] = counts.get(uid, 0) + 1
        del seed_recs

    if not pooled:
        return summary_row, []
    stability = {uid: pooled[uid] / counts[uid] for uid in pooled}

    activity = dio.load_user_activity(dataset_dir, dataset)
    per_user_rows, jacc, logact = [], [], []
    for uid, jac in stability.items():
        act = activity.get(uid)
        if not act:
            continue
        la = math.log10(act)
        per_user_rows.append({"group": group, "model": model, "dataset": dataset,
                             "user_id": uid, "mean_list_jaccard": jac,
                             "log_activity": la})
        jacc.append(jac)
        logact.append(la)

    summary_row["n_users"] = len(jacc)
    if len(jacc) >= min_n:
        rho, p = dstats.spearman_greater(logact, jacc)
        summary_row.update({"spearman_rho": rho, "p_spearman": p,
                           "significant": bool(p == p and p < alpha)})
    return summary_row, per_user_rows


def _table_tex(rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 09_build_h9_user_itemset_stability.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H9 (user itemset stability): one-sided Spearman correlation, per user, "
        r"between log$_{10}$ training-interaction count and the mean pairwise Jaccard "
        r"similarity of that user's cross-seed top-$k$ recommendation list, pooled across "
        r"each group's configs. $^*$ marks $p < %.2f$.}"
        % alpha,
        r"\label{tab:h9_user_itemset_stability}",
        r"\small",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Model & Dataset & $n$ users & $\rho$ & $p$\\",
        r"\midrule",
    ]
    for r in rows:
        p_str = "n/a" if r["p_spearman"] != r["p_spearman"] else f"{r['p_spearman']:.2e}" + ("$^*$" if r["significant"] else "")
        lines.append(f"{r['model']} & {_stylize_dataset(r['dataset'])} & {r['n_users']} & "
                    f"{r['spearman_rho']:+.3f} & {p_str}" + r"\\")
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
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"09_build_h9_user_itemset_stability.py: no groups found for "
                          f"coverage in {cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h9_user_itemset_stability")
    csv_path = out_dir / "h9_summary.csv"
    tex_path = out_dir / "h9_summary.tex"
    per_user_dir = out_dir / "h9_per_user"
    if skip.already_done(csv_path, tex_path, force=args.force):
        print(f"09_build_h9_user_itemset_stability.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)  # scipy: divergence_stats' Spearman test

    payloads = [(cfg.paths["results_dir"], cfg.paths["dataset_dir"], model, dataset, protocol,
               k, alpha, min_n) for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="09_build_h9_user_itemset_stability.py: per-group raw-recs scan")
    rows = [r for r, _ in results]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    per_user_dir.mkdir(parents=True, exist_ok=True)
    for r, per_user_rows in results:
        if not per_user_rows:
            continue
        p = per_user_dir / f"{r['group']}.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_user_rows[0].keys()))
            w.writeheader()
            w.writerows(per_user_rows)
    print(f"wrote {per_user_dir}/*.csv")

    tex_path.write_text(_table_tex(rows, alpha))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
