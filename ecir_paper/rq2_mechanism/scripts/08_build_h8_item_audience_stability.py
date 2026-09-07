#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/08_build_h8_item_audience_stability.py — H8: are more
popular items recommended to a more *consistent audience* across model seeds, beyond H1's
persistence-fraction framing?

H1 (01_build_h1_popularity_persistence.py) asks, per (user, item) pair, whether that item
recurs in >=2 of the user's 10 seed-runs. H8 instead asks it item-first: for item i, build its
per-seed *audience* -- the set of users who received i in their top-k list that seed -- and
measure the average pairwise Jaccard similarity of that audience across seeds. An item whose
audience is nearly identical seed-to-seed is being recommended to (almost) the same people
regardless of weight init; an item whose audience reshuffles every seed is not. Correlate
(one-sided Spearman, expect rho > 0) that per-item audience-stability against the item's raw
training-interaction count (log10) -- the same popularity proxy H1/H2 use
(common/divergence_io.py:load_item_popularity(), reimplementing repo-root
divergence_analysis.py's load_popularity() rather than importing it, per this module's own
convention -- see rq2_mechanism's README note on why H4+ don't extend the repo-root script).

Reads results/{group}/{config}/recs_*.csv directly (common/divergence_io.py), same as H4-H7 --
there is no precomputed CSV for this anywhere in the repo. Per config: for every item that has
a nonempty audience in >=2 of that config's seeds, average pairwise Jaccard over just the seeds
it does appear in (seeds where the item wasn't recommended to anybody are excluded from that
item's pairwise set entirely, rather than treated as an empty-vs-empty pair -- otherwise items
almost never recommended would trivially score audience-jaccard=1.0 by both sides being empty,
which would bias the correlation in exactly the direction the hypothesis predicts). Per-item
results are then pooled across a group's configs (mean per item, same pooling H6 applies to
per-user stability) before the one group-level Spearman test, so the reported n is the number
of distinct items with enough seed coverage in at least one config, not the number of
(config, item) pairs.

Output:
  h8_summary.csv           one row per group: n_items, spearman_rho, p_spearman, significant
  h8_summary.tex            condensed LaTeX table, same rows
  h8_per_item/{group}.csv   item_id, mean_audience_jaccard, log_popularity -- the scatter data
                            behind the correlation, for a paper figure if wanted later

Usage:
    python3 08_build_h8_item_audience_stability.py
    python3 08_build_h8_item_audience_stability.py --config ../../config_test.yaml   # 1 group, quick
    python3 08_build_h8_item_audience_stability.py --force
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


def _config_item_jaccard(seed_recs: dict, k: int) -> dict:
    """{item_id: mean_pairwise_audience_jaccard}, restricted to items with a
    nonempty audience in >=2 seeds (see module docstring for why)."""
    audiences: dict = {}
    for seed, recs in seed_recs.items():
        for uid, items in recs.items():
            for item in items[:k]:
                audiences.setdefault(item, {}).setdefault(seed, set()).add(uid)

    out = {}
    for item, by_seed in audiences.items():
        seeds = sorted(by_seed)
        if len(seeds) < 2:
            continue
        pairs = list(itertools.combinations(seeds, 2))
        vals = [dio.jaccard(by_seed[s1], by_seed[s2]) for s1, s2 in pairs]
        out[item] = sum(vals) / len(vals)
    return out


def _process_group(payload: tuple) -> tuple:
    results_dir, dataset_dir, model, dataset, protocol, k, alpha, min_n = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    summary_row = {"group": group, "model": model, "dataset": dataset,
                   "n_items": 0, "spearman_rho": float("nan"),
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
        for item, val in _config_item_jaccard(seed_recs, k).items():
            pooled[item] = pooled.get(item, 0.0) + val
            counts[item] = counts.get(item, 0) + 1
        del seed_recs

    if not pooled:
        return summary_row, []
    stability = {item: pooled[item] / counts[item] for item in pooled}

    popularity = dio.load_item_popularity(dataset_dir, dataset)
    per_item_rows, jacc, logpop = [], [], []
    for item, jac in stability.items():
        pop = popularity.get(item)
        if not pop:
            continue
        lp = math.log10(pop)
        per_item_rows.append({"group": group, "model": model, "dataset": dataset,
                             "item_id": item, "mean_audience_jaccard": jac,
                             "log_popularity": lp})
        jacc.append(jac)
        logpop.append(lp)

    summary_row["n_items"] = len(jacc)
    if len(jacc) >= min_n:
        rho, p = dstats.spearman_greater(logpop, jacc)
        summary_row.update({"spearman_rho": rho, "p_spearman": p,
                           "significant": bool(p == p and p < alpha)})
    return summary_row, per_item_rows


def _table_tex(rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 08_build_h8_item_audience_stability.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H8 (item audience stability): one-sided Spearman correlation, per item, "
        r"between log$_{10}$ training popularity and the mean pairwise Jaccard similarity of "
        r"that item's cross-seed recommendation audience (the set of users it was "
        r"recommended to), pooled across each group's configs. $^*$ marks $p < %.2f$.}"
        % alpha,
        r"\label{tab:h8_item_audience_stability}",
        r"\small",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Model & Dataset & $n$ items & $\rho$ & $p$\\",
        r"\midrule",
    ]
    for r in rows:
        p_str = "n/a" if r["p_spearman"] != r["p_spearman"] else f"{r['p_spearman']:.2e}" + ("$^*$" if r["significant"] else "")
        lines.append(f"{r['model']} & {_stylize_dataset(r['dataset'])} & {r['n_items']} & "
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
        raise SystemExit(f"08_build_h8_item_audience_stability.py: no groups found for "
                          f"coverage in {cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h8_item_audience_stability")
    csv_path = out_dir / "h8_summary.csv"
    tex_path = out_dir / "h8_summary.tex"
    per_item_dir = out_dir / "h8_per_item"
    if skip.already_done(csv_path, tex_path, force=args.force):
        print(f"08_build_h8_item_audience_stability.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)  # scipy: divergence_stats' Spearman test

    payloads = [(cfg.paths["results_dir"], cfg.paths["dataset_dir"], model, dataset, protocol,
               k, alpha, min_n) for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="08_build_h8_item_audience_stability.py: per-group raw-recs scan")
    rows = [r for r, _ in results]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    per_item_dir.mkdir(parents=True, exist_ok=True)
    for r, per_item_rows in results:
        if not per_item_rows:
            continue
        p = per_item_dir / f"{r['group']}.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_item_rows[0].keys()))
            w.writeheader()
            w.writerows(per_item_rows)
    print(f"wrote {per_item_dir}/*.csv")

    tex_path.write_text(_table_tex(rows, alpha))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
