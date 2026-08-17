#!/usr/bin/env python3
r"""
crossregret_test.py — statistically tests whether the same-seed (diagonal)
val->test regret is lower than the cross-seed (off-diagonal) val->test
regret: does picking a configuration via a seed's own validation ranking
generalize better to that same seed's test split than to another seed's?

Reads analysis/{group}/cross_regret_ndcgat10.csv (selection_seed, eval_seed,
val_test_abs_regret), produced by the existing analyze.py pipeline.  For
every evaluation seed t, the diagonal cell is regret(t, t) -- configuration
selected AND evaluated on seed t's own splits -- and the off-diagonal cells
are regret(s, t) for s != t -- configuration selected via a *different*
seed's validation ranking, still evaluated on seed t's test split.

Test: one-sided paired Wilcoxon signed-rank, matched by evaluation seed t
(reusing divergence_analysis.py's helpers):
    diff(t) = mean_{s!=t} regret(s,t) - regret(t,t)
    H: median(diff) > 0, i.e. diagonal regret < off-diagonal regret.
Effect size: matched-pairs rank-biserial correlation (wilcoxon_rank_biserial).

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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import divergence_analysis as da

DEFAULT_MODELS = ["BPR", "NeuMF", "BERT4Rec", "SASRec"]
DEFAULT_DATASETS = ["ml-1m", "Amazon-All-Beauty", "steam-merged"]


def find_group_dir(analysis_dir: Path, model: str, dataset: str):
    matches = sorted(p for p in analysis_dir.glob(f"{model}_{dataset}_*")
                     if (p / "cross_regret_ndcgat10.csv").exists())
    return matches[0] if matches else None


def load_regret_matrix(path: Path):
    """-> (seeds, {(sel, eval): val_test_abs_regret})."""
    df = pd.read_csv(path, usecols=["selection_seed", "eval_seed", "val_test_abs_regret"])
    seeds = sorted(set(df["selection_seed"]) | set(df["eval_seed"]))
    regret = {(int(r.selection_seed), int(r.eval_seed)): float(r.val_test_abs_regret)
              for r in df.itertuples()}
    return seeds, regret


def diag_offdiag(seeds, regret):
    """-> (diag[], offdiag_mean_per_seed[], paired_diff[])."""
    diag, offdiag_mean, paired_diff = [], [], []
    for t in seeds:
        d = regret[(t, t)]
        others = [regret[(s, t)] for s in seeds if s != t]
        diag.append(d)
        offdiag_mean.append(float(np.mean(others)))
        paired_diff.append(float(np.mean(others) - d))
    return np.array(diag), np.array(offdiag_mean), np.array(paired_diff)


def _process_group(task):
    model, dataset, analysis_dir, out_dir, alpha = task
    gdir = find_group_dir(analysis_dir, model, dataset)
    group = gdir.name if gdir else f"{model}_{dataset}"
    print(f"=== {group} (pid {os.getpid()}) ===", flush=True)
    if gdir is None:
        print(f"  [{model}_{dataset}] no cross_regret_ndcgat10.csv found, skipping",
              flush=True)
        return None

    seeds, regret = load_regret_matrix(gdir / "cross_regret_ndcgat10.csv")
    diag, offdiag_mean, paired_diff = diag_offdiag(seeds, regret)

    odir = out_dir / group
    odir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "eval_seed": seeds,
        "diag_regret": diag,
        "offdiag_mean_regret": offdiag_mean,
        "diff_offdiag_minus_diag": paired_diff,
    }).to_csv(odir / "crossregret_test.csv", index=False)

    p_wilcoxon = da.wilcoxon_greater(paired_diff)
    rb_wilcoxon = da.wilcoxon_rank_biserial(paired_diff)

    print(f"  n_seeds={len(seeds)}  mean_diag={diag.mean():.6f}  "
          f"mean_offdiag={offdiag_mean.mean():.6f}  "
          f"wilcoxon p={p_wilcoxon:.3e} (rb={rb_wilcoxon:+.3f})",
          flush=True)

    return {
        "group": group, "model": model, "dataset": dataset, "n_seeds": len(seeds),
        "mean_diag": float(diag.mean()), "mean_offdiag": float(offdiag_mean.mean()),
        "p_wilcoxon": p_wilcoxon, "rank_biserial_wilcoxon": rb_wilcoxon,
        "paired_diff": paired_diff,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--analysis-dir", default="analysis", type=Path)
    ap.add_argument("--out-dir", default="crossregret_test", type=Path)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--parallel", type=int, default=1,
                    help="groups to process concurrently, each in its own "
                         "process (default 1 = sequential; 0 = os.cpu_count())")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(model, dataset, args.analysis_dir, args.out_dir, args.alpha)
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

    pooled_diff = np.concatenate([r["paired_diff"] for r in results])
    pooled_p_wilcoxon = da.wilcoxon_greater(pooled_diff)
    pooled_rb_wilcoxon = da.wilcoxon_rank_biserial(pooled_diff)

    summary_rows = []
    for r, pw_h in zip(results, p_wilcoxon_holm):
        summary_rows.append({
            "group": r["group"], "model": r["model"], "dataset": r["dataset"],
            "n_seeds": r["n_seeds"], "mean_diag": r["mean_diag"],
            "mean_offdiag": r["mean_offdiag"],
            "p_wilcoxon": r["p_wilcoxon"], "p_wilcoxon_holm": pw_h,
            "rank_biserial_wilcoxon": r["rank_biserial_wilcoxon"],
        })
    summary_rows.append({
        "group": "POOLED", "model": "", "dataset": "",
        "n_seeds": len(pooled_diff),
        "mean_diag": float(np.mean([r["mean_diag"] for r in results])),
        "mean_offdiag": float(np.mean([r["mean_offdiag"] for r in results])),
        "p_wilcoxon": pooled_p_wilcoxon, "p_wilcoxon_holm": np.nan,
        "rank_biserial_wilcoxon": pooled_rb_wilcoxon,
    })
    pd.DataFrame(summary_rows).to_csv(args.out_dir / "summary.csv", index=False)

    def verdict(p, alpha):
        return "n/a" if p is None or np.isnan(p) else (
            f"p={p:.3e} {'*' if p < alpha else 'ns'}")

    print("\n" + "=" * 100)
    print("Per-group verdicts (H: diagonal val->test regret < off-diagonal, "
          "paired Wilcoxon by eval seed)")
    print("=" * 100)
    for r, pw_h in zip(results, p_wilcoxon_holm):
        print(f"{r['group']:45s}  diag={r['mean_diag']:.6f}  "
              f"offdiag={r['mean_offdiag']:.6f}  "
              f"wilcoxon {verdict(pw_h, args.alpha)} (rb={r['rank_biserial_wilcoxon']:+.3f})")

    print("\nPOOLED across all groups:")
    print(f"  wilcoxon {verdict(pooled_p_wilcoxon, args.alpha)} "
          f"(rb={pooled_rb_wilcoxon:+.3f})")
    print(f"\nwrote {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
