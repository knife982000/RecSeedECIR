#!/usr/bin/env python3
r"""
crossregret_test.py — statistically tests whether the same-seed (diagonal)
val->test regret is lower than the cross-seed (off-diagonal) val->test
regret: does picking a configuration via a seed's own validation ranking
generalize better to that same seed's test split than to another seed's?

Reads results/{group}/{config}/metrics_{config}_seed_{N}.csv (test) and
metrics_val_{config}_seed_{N}.csv (val) directly -- NOT analyze.py's
precomputed analysis/{group}/cross_regret_ndcgat10.csv. This script used to
read that CSV, but that meant depending on analyze.py having already run
AND inheriting its internal rounding (round(...,6) for absolute regret,
round(...,4) for relative) -- both sidestepped now by recomputing the same
val->test oracle-regret quantity fresh, at full float64 precision, the same
way ecir_paper/rq3_distribution/scripts/06_build_segment_crossregret_test.py
already does for its own per-segment version of this test. For every
evaluation seed t, the diagonal cell is regret(t, t) -- configuration
selected AND evaluated on seed t's own splits -- and the off-diagonal cells
are regret(s, t) for s != t -- configuration selected via a *different*
seed's validation ranking, still evaluated on seed t's test split. Per
config/seed: chosen(s) = argmax over configs of that config's mean
validation score at seed s; oracle(t) = max over configs of that config's
mean test score at seed t; regret(s, t) = oracle(t) - test score of
chosen(s) at seed t.

Test: one-sided paired Wilcoxon signed-rank, matched by evaluation seed t
(reusing divergence_analysis.py's helpers):
    diff(t) = mean_{s!=t} regret(s,t) - regret(t,t)
    H: median(diff) > 0, i.e. diagonal regret < off-diagonal regret.
Effect size: matched-pairs rank-biserial correlation (wilcoxon_rank_biserial).

Run TWICE per group, once on val_test_abs_regret (raw metric points) and
once on val_test_rel_regret_pct (% of that eval seed's own oracle score) --
same columns, `_rel_pct` suffix on the second set. Absolute regret alone is
scale-sensitive when POOLED across groups whose oracle scores differ by
orders of magnitude (Amazon ~1e-4 vs ml-1m ~1e-1): the pooled Wilcoxon rank
sum is then dominated by whichever groups happen to have the largest raw
regret, not whichever have the strongest proportional effect. Relative
regret normalizes each eval seed's diff by its own oracle score before
pooling, making the POOLED test actually comparable across groups -- the
same reasoning ecir_paper/rq3_distribution/scripts/
06_build_segment_crossregret_test.py already applies one level down, across
user segments within a group. Both are kept side by side (not one replacing
the other) since relative regret has its own failure mode -- it can swing
wildly when the oracle score itself is near zero, exactly the caveat
ecir_paper/RESULTS_ANALYSIS.md documents for Amazon.

Pairing by eval seed is the point: it only requires the N eval seeds to be
independent of each other, which is defensible (different model-seed runs
of the same protocol).  An unpaired test over all N*(N-1) off-diagonal
cells was considered and dropped -- those cells are not independent (cells
sharing a column share the same eval-seed oracle, cells sharing a row share
the same selected configuration), so an unpaired test's p-value would be
anti-conservative there.

Per-group p-values are Holm-adjusted within the family of requested groups.
A POOLED test concatenates the raw per-eval-seed diffs across all groups
and re-runs the test once, following the same "concatenate raw
observations, don't average per-group statistics" pooling convention used
in divergence_analysis(_v2).py.  Caveat: pooling assumes regret scale is
roughly comparable across groups; the per-group Holm-adjusted verdicts are
the scale-robust cross-check.

Groups are processed in parallel, one OS process per group.

Output: crossregret_test/{group}/crossregret_test.csv  (per-eval-seed diag/offdiag detail)
        crossregret_test/summary.csv             (one row per group, plus POOLED)

Usage (numpy/pandas/scipy required):
    python3 crossregret_test.py
    python3 crossregret_test.py --models BPR NeuMF --datasets ml-1m
    python3 crossregret_test.py --parallel 12
"""

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import divergence_analysis as da

DEFAULT_MODELS = ["BPR", "NeuMF", "BERT4Rec", "SASRec"]
DEFAULT_DATASETS = ["ml-1m", "Amazon-All-Beauty", "steam-merged"]


def find_group_dir(results_dir: Path, model: str, dataset: str):
    matches = sorted(p for p in results_dir.glob(f"{model}_{dataset}_*")
                     if p.is_dir() and any(any(cd.glob("metrics_*_seed_*.csv"))
                                           for cd in p.iterdir() if cd.is_dir()))
    return matches[0] if matches else None


def discover_configs(group_dir: Path) -> list:
    return sorted(d.name for d in group_dir.iterdir()
                 if d.is_dir() and any(d.glob("metrics_*_seed_*.csv")))


def _find_seed_files(config_dir: Path, config: str, val: bool = False) -> dict:
    prefix = f"metrics_val_{config}_seed_" if val else f"metrics_{config}_seed_"
    seeds = {}
    for f in sorted(config_dir.glob(f"{prefix}*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def load_group_means(group_dir: Path, col: str) -> dict:
    """-> {config: {seed: {'val': mean, 'test': mean}}} -- only seeds present
    in BOTH the test and val metrics files for that config (matching
    analyze.py's own load_group()'s requirement)."""
    data = {}
    for config in discover_configs(group_dir):
        cdir = group_dir / config
        test_files = _find_seed_files(cdir, config, val=False)
        val_files = _find_seed_files(cdir, config, val=True)
        for seed in sorted(set(test_files) & set(val_files)):
            test_mean = float(pd.read_csv(test_files[seed], usecols=[col])[col].mean())
            val_mean = float(pd.read_csv(val_files[seed], usecols=[col])[col].mean())
            data.setdefault(config, {})[seed] = {"val": val_mean, "test": test_mean}
    return data


def compute_regret_matrix(data: dict):
    """-> (seeds, regret_abs, regret_rel_pct), each {(sel, eval): value} --
    the same val->test oracle-regret quantity analyze.py's
    analysis_cross_regret computes, but at full float64 precision (no
    intermediate rounding) and derived directly from results/."""
    all_seeds = sorted({s for cdata in data.values() for s in cdata})

    chosen = {}
    for s_sel in all_seeds:
        val_sel = {c: cdata[s_sel]["val"] for c, cdata in data.items() if s_sel in cdata}
        if len(val_sel) < 2:
            continue
        chosen[s_sel] = max(val_sel, key=val_sel.get)

    regret_abs, regret_rel = {}, {}
    for s_eval in all_seeds:
        test_eval = {c: cdata[s_eval]["test"] for c, cdata in data.items() if s_eval in cdata}
        if len(test_eval) < 2:
            continue
        oracle = max(test_eval.values())
        for s_sel, c in chosen.items():
            if c not in test_eval:
                continue
            score = test_eval[c]
            regret_abs[(s_sel, s_eval)] = oracle - score
            regret_rel[(s_sel, s_eval)] = 100.0 * (oracle - score) / oracle if oracle > 0 else 0.0
    return all_seeds, regret_abs, regret_rel


def diag_offdiag(seeds, regret):
    """-> (used_seeds[], diag[], offdiag_mean_per_seed[], paired_diff[]) --
    an eval seed t is included only if regret[(t,t)] and at least one
    regret[(s,t)] for s != t are defined; incomplete eval seeds are skipped
    rather than raising (raw results/ data isn't pre-validated for
    completeness the way analyze.py's own CSV output was)."""
    used_seeds, diag, offdiag_mean, paired_diff = [], [], [], []
    for t in seeds:
        if (t, t) not in regret:
            continue
        others = [regret[(s, t)] for s in seeds if s != t and (s, t) in regret]
        if not others:
            continue
        d = regret[(t, t)]
        used_seeds.append(t)
        diag.append(d)
        offdiag_mean.append(float(np.mean(others)))
        paired_diff.append(float(np.mean(others) - d))
    return used_seeds, np.array(diag), np.array(offdiag_mean), np.array(paired_diff)


def _process_group(task):
    model, dataset, results_dir, out_dir, alpha, metric = task
    gdir = find_group_dir(results_dir, model, dataset)
    group = gdir.name if gdir else f"{model}_{dataset}"
    print(f"=== {group} (pid {os.getpid()}) ===", flush=True)
    if gdir is None:
        print(f"  [{model}_{dataset}] no result group found under {results_dir}, skipping",
              flush=True)
        return None

    data = load_group_means(gdir, metric)
    if not data:
        print(f"  [{group}] no usable test/val metrics found, skipping", flush=True)
        return None
    seeds, regret_abs, regret_rel = compute_regret_matrix(data)
    if len(seeds) < 2:
        print(f"  [{group}] fewer than 2 seeds with usable data, skipping", flush=True)
        return None
    used_seeds, diag, offdiag_mean, paired_diff = diag_offdiag(seeds, regret_abs)
    used_seeds_rel, diag_rel, offdiag_mean_rel, paired_diff_rel = diag_offdiag(seeds, regret_rel)
    if len(used_seeds) < 2 or used_seeds != used_seeds_rel:
        print(f"  [{group}] abs/rel_pct eval-seed coverage mismatch or too few usable "
              f"seeds, skipping", flush=True)
        return None

    odir = out_dir / group
    odir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "eval_seed": used_seeds,
        "diag_regret": diag,
        "offdiag_mean_regret": offdiag_mean,
        "diff_offdiag_minus_diag": paired_diff,
        "diag_regret_rel_pct": diag_rel,
        "offdiag_mean_regret_rel_pct": offdiag_mean_rel,
        "diff_offdiag_minus_diag_rel_pct": paired_diff_rel,
    }).to_csv(odir / "crossregret_test.csv", index=False)

    p_wilcoxon = da.wilcoxon_greater(paired_diff)
    rb_wilcoxon = da.wilcoxon_rank_biserial(paired_diff)
    p_wilcoxon_rel = da.wilcoxon_greater(paired_diff_rel)
    rb_wilcoxon_rel = da.wilcoxon_rank_biserial(paired_diff_rel)

    print(f"  n_seeds={len(used_seeds)}  mean_diag={diag.mean():.6f}  "
          f"mean_offdiag={offdiag_mean.mean():.6f}  "
          f"wilcoxon p={p_wilcoxon:.3e} (rb={rb_wilcoxon:+.3f})  |  "
          f"rel_pct mean_diag={diag_rel.mean():.3f}%  "
          f"mean_offdiag={offdiag_mean_rel.mean():.3f}%  "
          f"wilcoxon p={p_wilcoxon_rel:.3e} (rb={rb_wilcoxon_rel:+.3f})",
          flush=True)

    return {
        "group": group, "model": model, "dataset": dataset, "n_seeds": len(used_seeds),
        "mean_diag": float(diag.mean()), "mean_offdiag": float(offdiag_mean.mean()),
        "p_wilcoxon": p_wilcoxon, "rank_biserial_wilcoxon": rb_wilcoxon,
        "paired_diff": paired_diff,
        "mean_diag_rel_pct": float(diag_rel.mean()),
        "mean_offdiag_rel_pct": float(offdiag_mean_rel.mean()),
        "p_wilcoxon_rel_pct": p_wilcoxon_rel, "rank_biserial_wilcoxon_rel_pct": rb_wilcoxon_rel,
        "paired_diff_rel_pct": paired_diff_rel,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--out-dir", default="crossregret_test", type=Path)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--parallel", type=int, default=1,
                    help="groups to process concurrently, each in its own "
                         "process (default 1 = sequential; 0 = os.cpu_count())")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(model, dataset, args.results_dir, args.out_dir, args.alpha, args.metric)
             for model in args.models for dataset in args.datasets]

    n_workers = args.parallel if args.parallel > 0 else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(tasks)))

    results = []
    if n_workers == 1:
        for t in tasks:
            r = _process_group(t)
            if r is not None:
                results.append(r)
    else:
        print(f"Processing {len(tasks)} groups with {n_workers} parallel "
              f"worker processes...")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_process_group, t): t for t in tasks}
            for fut in as_completed(futures):
                model, dataset, *_ = futures[fut]
                try:
                    r = fut.result()
                    if r is not None:
                        results.append(r)
                except Exception as exc:
                    print(f"!! {model}_{dataset} failed: {exc!r}")

    if not results:
        print("No groups produced results.")
        return

    results.sort(key=lambda r: (r["model"], r["dataset"]))

    p_wilcoxon_holm = da.holm([r["p_wilcoxon"] for r in results])
    p_wilcoxon_rel_holm = da.holm([r["p_wilcoxon_rel_pct"] for r in results])

    pooled_diff = np.concatenate([r["paired_diff"] for r in results])
    pooled_p_wilcoxon = da.wilcoxon_greater(pooled_diff)
    pooled_rb_wilcoxon = da.wilcoxon_rank_biserial(pooled_diff)

    pooled_diff_rel = np.concatenate([r["paired_diff_rel_pct"] for r in results])
    pooled_p_wilcoxon_rel = da.wilcoxon_greater(pooled_diff_rel)
    pooled_rb_wilcoxon_rel = da.wilcoxon_rank_biserial(pooled_diff_rel)

    summary_rows = []
    for r, pw_h, pw_rel_h in zip(results, p_wilcoxon_holm, p_wilcoxon_rel_holm):
        summary_rows.append({
            "group": r["group"], "model": r["model"], "dataset": r["dataset"],
            "n_seeds": r["n_seeds"], "mean_diag": r["mean_diag"],
            "mean_offdiag": r["mean_offdiag"],
            "p_wilcoxon": r["p_wilcoxon"], "p_wilcoxon_holm": pw_h,
            "rank_biserial_wilcoxon": r["rank_biserial_wilcoxon"],
            "mean_diag_rel_pct": r["mean_diag_rel_pct"],
            "mean_offdiag_rel_pct": r["mean_offdiag_rel_pct"],
            "p_wilcoxon_rel_pct": r["p_wilcoxon_rel_pct"], "p_wilcoxon_rel_pct_holm": pw_rel_h,
            "rank_biserial_wilcoxon_rel_pct": r["rank_biserial_wilcoxon_rel_pct"],
        })
    summary_rows.append({
        "group": "POOLED", "model": "", "dataset": "",
        "n_seeds": len(pooled_diff),
        "mean_diag": float(np.mean([r["mean_diag"] for r in results])),
        "mean_offdiag": float(np.mean([r["mean_offdiag"] for r in results])),
        "p_wilcoxon": pooled_p_wilcoxon, "p_wilcoxon_holm": np.nan,
        "rank_biserial_wilcoxon": pooled_rb_wilcoxon,
        "mean_diag_rel_pct": float(np.mean([r["mean_diag_rel_pct"] for r in results])),
        "mean_offdiag_rel_pct": float(np.mean([r["mean_offdiag_rel_pct"] for r in results])),
        "p_wilcoxon_rel_pct": pooled_p_wilcoxon_rel, "p_wilcoxon_rel_pct_holm": np.nan,
        "rank_biserial_wilcoxon_rel_pct": pooled_rb_wilcoxon_rel,
    })
    pd.DataFrame(summary_rows).to_csv(args.out_dir / "summary.csv", index=False)

    def verdict(p, alpha):
        return "n/a" if p is None or np.isnan(p) else (
            f"p={p:.3e} {'*' if p < alpha else 'ns'}")

    print("\n" + "=" * 100)
    print("Per-group verdicts (H: diagonal val->test regret < off-diagonal, "
          "paired Wilcoxon by eval seed)")
    print("=" * 100)
    for r, pw_h, pw_rel_h in zip(results, p_wilcoxon_holm, p_wilcoxon_rel_holm):
        print(f"{r['group']:45s}  diag={r['mean_diag']:.6f}  "
              f"offdiag={r['mean_offdiag']:.6f}  "
              f"wilcoxon {verdict(pw_h, args.alpha)} (rb={r['rank_biserial_wilcoxon']:+.3f})  |  "
              f"rel_pct diag={r['mean_diag_rel_pct']:.3f}%  "
              f"offdiag={r['mean_offdiag_rel_pct']:.3f}%  "
              f"wilcoxon {verdict(pw_rel_h, args.alpha)} (rb={r['rank_biserial_wilcoxon_rel_pct']:+.3f})")

    print("\nPOOLED across all groups:")
    print(f"  abs      wilcoxon {verdict(pooled_p_wilcoxon, args.alpha)} "
          f"(rb={pooled_rb_wilcoxon:+.3f})")
    print(f"  rel_pct  wilcoxon {verdict(pooled_p_wilcoxon_rel, args.alpha)} "
          f"(rb={pooled_rb_wilcoxon_rel:+.3f})")
    print(f"\nwrote {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
