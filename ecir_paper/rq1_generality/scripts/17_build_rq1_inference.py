#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/17_build_rq1_inference.py — pair-level inference and effect sizes
for RQ1, computed from 11_build_config_seed_means.py (config_seed_means.csv, regret_matrix.csv)
and 13_build_multiseed_selection.py (multiseed_summary.csv). The statistical unit is the
model-dataset pair; every pooled number is reported next to its per-dataset breakdown.

Per pair (12 pairs, 10 seeds each):
  same, cross       mean same-seed and cross-seed regret (relative %, and absolute NDCG@10)
                    exactly as in the regret matrix: same = mean_t R[t, t], cross = mean_t
                    mean_{s != t} R[s, t]; R uses the evaluation seed's own test oracle.
  perm_p            exact matching-permutation test (all 10! matchings of selection seeds to
                    evaluation seeds): under H0 the validation run of seed s carries no more
                    information about the test run of seed s than about any other seed, so every
                    matching is equally likely. Statistic: sum of the matched cells; one-sided p =
                    share of matchings whose matched sum is <= the diagonal sum (ties count
                    against the hypothesis). Holm over the non-tied pairs.
  boot_*            95% percentile intervals from a within-pair seed bootstrap (B = 2,000; the ten
                    seeds are resampled with replacement; same = mean of R[b_i, b_i]; cross = mean
                    over evaluation draws j of the mean of R[b_i, b_j] over draws i with a
                    different seed; off-diagonal cells with identical seeds are never used).
                    Dataset-level intervals average the four pairs within each replicate.
  icc_test          one-way ICC(1) of per-seed test NDCG@10 on configuration (10 seeds per
                    configuration): the share of test variance explained by the configuration.
  range_over_sd     range of the configuration means divided by the pooled within-configuration
                    seed SD.
  optimism          reported single-seed score of the selected configuration minus the mean test
                    score of the same configuration retrained with the other nine seeds,
                    T(c*(s,V), s) - mean_{t != s} T(c*(s,V), t), mean over s (relative % of the
                    retrained mean, and absolute).
  val_eq_test       seeds whose validation winner is also the test winner; chance baseline 10/|C|
                    (tests.csv, row val_eq_test_total: value = observed total, reference = sum of
                    the chance baselines; row spearman_icc_vs_distinct_winners: value = rho).
  m1, m9            cross-seed regret with selection on 1 and on 9 other seeds' validation mean
                    (13_build_multiseed_selection.py) and a seed-bootstrap interval for m1 - m9
                    (per replicate: selection on the mean validation score of all resampled runs
                    whose seed differs from the evaluation draw).
  test_rule         regret of the configuration with the best mean TEST score over the other nine
                    seeds (13's test_floor), and whether it exceeds m9.
Across pairs: exact binomial sign tests (cross > same; m9 < m1), the pooled one-sided Wilcoxon over
the 120 evaluation seeds (secondary; zero differences dropped), Spearman rank correlation of the ICC
with the number of distinct validation winners, and the model-level check: within each model family
and dataset, does selecting each model's configuration with seed s change which model wins on test?

Output (ecir_paper/rq1_generality/output/rq1_inference/):
  pair_summary.csv, dataset_summary.csv, tests.csv, model_flips.csv

Usage:
    python3 17_build_rq1_inference.py [--boot 2000] [--seed 2027] [--force]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import divergence_stats as dstats                    # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global RQ1_OUT, OUT_DIR
    RQ1_OUT = cfg.out_dir("rq1")
    OUT_DIR = RQ1_OUT / "rq1_inference"


_bind_paths(cfgmod.load())

DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
FAMILIES = [("BPR", "NeuMF"), ("SASRec", "BERT4Rec")]
EPS = 1e-12


def _perm_matrix(n: int):
    import numpy as np
    return np.array(list(itertools.permutations(range(n))), dtype=np.int8)


def _perm_pvalue(M, perms) -> float:
    """One-sided exact p: share of matchings pi with sum_t M[pi(t), t] <= sum_t M[t, t]."""
    import numpy as np
    n = M.shape[0]
    obs = float(np.trace(M))
    cols = np.arange(n)
    count = 0
    for start in range(0, len(perms), 400_000):
        chunk = perms[start:start + 400_000].astype(np.int64)
        sums = M[chunk, cols].sum(axis=1)
        count += int((sums <= obs + EPS).sum())
    return count / len(perms)


def _same_cross(M):
    import numpy as np
    n = M.shape[0]
    same = float(np.mean(np.diag(M)))
    cross = float(np.mean([np.mean([M[s, t] for s in range(n) if s != t]) for t in range(n)]))
    return same, cross


def _boot_same_cross(M, idx):
    import numpy as np
    same = float(np.mean(M[idx, idx]))
    per_t = []
    for j in range(len(idx)):
        others = [i for i in range(len(idx)) if idx[i] != idx[j]]
        if others:
            per_t.append(np.mean(M[idx[others], idx[j]]))
    return same, float(np.mean(per_t))


def _rel(T, oracle, c, j):
    return 100.0 * (oracle[j] - T[c, j]) / oracle[j] if oracle[j] > 0 else 0.0


def _boot_multiseed(V, T, idx):
    """m1 and m_rest for one bootstrap draw of seed indices."""
    import numpy as np
    oracle = T.max(axis=0)
    m1s, mrs = [], []
    for j in range(len(idx)):
        t = idx[j]
        others = [idx[i] for i in range(len(idx)) if idx[i] != t]
        if not others:
            continue
        m1s.append(np.mean([_rel(T, oracle, int(V[:, s].argmax()), t) for s in others]))
        mrs.append(_rel(T, oracle, int(V[:, others].mean(axis=1).argmax()), t))
    return float(np.mean(m1s)), float(np.mean(mrs))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / n for n in ("pair_summary.csv", "dataset_summary.csv", "tests.csv",
                                  "model_flips.csv")]
    if skip.already_done(*outs, force=args.force):
        print(f"17_build_rq1_inference.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    import pandas as pd
    from scipy import stats

    means = pd.read_csv(RQ1_OUT / "seed_means" / "config_seed_means.csv")
    regret = pd.read_csv(RQ1_OUT / "seed_means" / "regret_matrix.csv")
    multi = pd.read_csv(RQ1_OUT / "multiseed_selection" / "multiseed_summary.csv").set_index("group")
    per_seed = pd.read_csv(RQ1_OUT / "multiseed_selection" / "multiseed_per_eval_seed.csv")
    rng = np.random.default_rng(args.seed)
    perms = _perm_matrix(10)

    pair_rows, boot = [], {}
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            g = regret[(regret["model"] == model) & (regret["dataset"] == dataset)]
            if g.empty:
                continue
            group = g["group"].iloc[0]
            seeds = sorted(g["eval_seed"].unique())
            n = len(seeds)
            Mrel = g.pivot(index="sel_seed", columns="eval_seed",
                           values="regret_rel_pct").loc[seeds, seeds].to_numpy()
            Mabs = g.pivot(index="sel_seed", columns="eval_seed",
                           values="regret_abs").loc[seeds, seeds].to_numpy()
            same_r, cross_r = _same_cross(Mrel)
            same_a, cross_a = _same_cross(Mabs)
            tied = abs(cross_r - same_r) < EPS and abs(cross_a - same_a) < EPS
            p_rel = float("nan") if tied else _perm_pvalue(Mrel, perms)
            p_abs = float("nan") if tied else _perm_pvalue(Mabs, perms)

            m = means[means["group"] == group]
            cfgs = sorted(m["config"].unique())
            V = m.pivot(index="config", columns="seed", values="val").loc[cfgs, seeds].to_numpy()
            T = m.pivot(index="config", columns="seed", values="test").loc[cfgs, seeds].to_numpy()
            cm = T.mean(axis=1)
            msb = n * cm.var(ddof=1)
            msw = T.var(axis=1, ddof=1).mean()
            icc = (msb - msw) / (msb + (n - 1) * msw)
            icc_val = ((n * V.mean(axis=1).var(ddof=1) - V.var(axis=1, ddof=1).mean())
                       / (n * V.mean(axis=1).var(ddof=1) + (n - 1) * V.var(axis=1, ddof=1).mean()))
            opt_rel, opt_abs = [], []
            for j in range(n):
                c = int(V[:, j].argmax())
                others = [k for k in range(n) if k != j]
                retrained = T[c, others].mean()
                opt_abs.append(T[c, j] - retrained)
                opt_rel.append(100.0 * (T[c, j] - retrained) / retrained)
            winners = [int(V[:, j].argmax()) for j in range(n)]
            val_eq_test = sum(int(V[:, j].argmax() == T[:, j].argmax()) for j in range(n))

            b_same_r, b_cross_r, b_same_a, b_cross_a, b_m1, b_mr = [], [], [], [], [], []
            for _ in range(args.boot):
                idx = rng.integers(0, n, size=n)
                sr, cr = _boot_same_cross(Mrel, idx)
                sa, ca = _boot_same_cross(Mabs, idx)
                m1b, mrb = _boot_multiseed(V, T, idx)
                b_same_r.append(sr); b_cross_r.append(cr)
                b_same_a.append(sa); b_cross_a.append(ca)
                b_m1.append(m1b); b_mr.append(mrb)
            boot[(model, dataset)] = {k: np.array(v) for k, v in (
                ("same_rel", b_same_r), ("cross_rel", b_cross_r), ("same_abs", b_same_a),
                ("cross_abs", b_cross_a), ("m1", b_m1), ("mrest", b_mr))}
            B = boot[(model, dataset)]

            def ci(x):
                return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))

            mu = multi.loc[group]
            row = {
                "group": group, "model": model, "dataset": dataset, "n_configs": len(cfgs),
                "same_rel": same_r, "cross_rel": cross_r, "diff_rel": cross_r - same_r,
                "same_abs": same_a, "cross_abs": cross_a, "diff_abs": cross_a - same_a,
                "tied": tied, "perm_p_rel": p_rel, "perm_p_abs": p_abs,
                "diff_rel_ci_lo": ci(B["cross_rel"] - B["same_rel"])[0],
                "diff_rel_ci_hi": ci(B["cross_rel"] - B["same_rel"])[1],
                "diff_abs_ci_lo": ci(B["cross_abs"] - B["same_abs"])[0],
                "diff_abs_ci_hi": ci(B["cross_abs"] - B["same_abs"])[1],
                "mean_test_ndcg": float(T.mean()), "icc_test": float(icc), "icc_val": float(icc_val),
                "range_over_sd": float((cm.max() - cm.min()) / np.sqrt(msw)),
                "optimism_rel": float(np.mean(opt_rel)), "optimism_abs": float(np.mean(opt_abs)),
                "n_distinct_winners": len(set(winners)), "val_eq_test": val_eq_test,
                "chance_val_eq_test": n / len(cfgs),
                "m1": float(mu["m1"]), "m9": float(mu["m9"]),
                "m1_minus_m9": float(mu["m1"] - mu["m9"]),
                "m1_minus_mrest_ci_lo": ci(B["m1"] - B["mrest"])[0],
                "m1_minus_mrest_ci_hi": ci(B["m1"] - B["mrest"])[1],
                "test_rule": float(mu["test_floor"]),
                "test_rule_above_m9": bool(mu["test_floor"] > mu["m9"] + EPS),
            }
            pair_rows.append(row)
            print(f"{model:8s} {dataset:18s} same {same_r:6.2f} cross {cross_r:6.2f} "
                  f"perm p {p_rel:.4g} ICC {icc:+.3f} opt {np.mean(opt_rel):5.2f} "
                  f"m1-m9 {row['m1_minus_m9']:+.2f} [{row['m1_minus_mrest_ci_lo']:+.2f}, "
                  f"{row['m1_minus_mrest_ci_hi']:+.2f}]")

    ps = pd.DataFrame(pair_rows)
    nontied = ps[~ps["tied"]]
    holm = dstats.holm(nontied["perm_p_rel"].tolist())
    ps["perm_p_rel_holm"] = np.nan
    ps.loc[nontied.index, "perm_p_rel_holm"] = holm
    holm_a = dstats.holm(nontied["perm_p_abs"].tolist())
    ps["perm_p_abs_holm"] = np.nan
    ps.loc[nontied.index, "perm_p_abs_holm"] = holm_a

    # dataset-level summaries with bootstrap intervals (mean over the dataset's pairs per replicate)
    ds_rows = []
    for dataset in DATASET_ORDER + ["ALL"]:
        sub = ps if dataset == "ALL" else ps[ps["dataset"] == dataset]
        keys = [(r.model, r.dataset) for r in sub.itertuples()]
        rep = {k: np.mean([boot[p][k] for p in keys], axis=0) for k in
               ("same_rel", "cross_rel", "same_abs", "cross_abs", "m1", "mrest")}

        def ci(x):
            return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))

        r = {"dataset": dataset, "n_pairs": len(sub),
             "same_rel": sub["same_rel"].mean(), "cross_rel": sub["cross_rel"].mean(),
             "same_rel_ci": ci(rep["same_rel"]), "cross_rel_ci": ci(rep["cross_rel"]),
             "diff_rel_ci": ci(rep["cross_rel"] - rep["same_rel"]),
             "same_abs": sub["same_abs"].mean(), "cross_abs": sub["cross_abs"].mean(),
             "same_abs_ci": ci(rep["same_abs"]), "cross_abs_ci": ci(rep["cross_abs"]),
             "diff_abs_ci": ci(rep["cross_abs"] - rep["same_abs"]),
             "median_same_rel": sub["same_rel"].median(), "median_cross_rel": sub["cross_rel"].median(),
             "median_same_abs": sub["same_abs"].median(), "median_cross_abs": sub["cross_abs"].median(),
             "m1": sub["m1"].mean(), "m9": sub["m9"].mean(),
             "m1_minus_mrest_ci": ci(rep["m1"] - rep["mrest"]),
             "test_rule": sub["test_rule"].mean(),
             "optimism_rel_mean": sub["optimism_rel"].mean(),
             "optimism_abs_mean": sub["optimism_abs"].mean(),
             "icc_min": sub["icc_test"].min(), "icc_max": sub["icc_test"].max(),
             "mean_test_ndcg": sub["mean_test_ndcg"].mean(),
             "share_of_pooled_same": sub["same_rel"].sum() / ps["same_rel"].sum(),
             "share_of_pooled_cross": sub["cross_rel"].sum() / ps["cross_rel"].sum()}
        ds_rows.append({k: (f"{v[0]:.6g};{v[1]:.6g}" if isinstance(v, tuple) else v)
                        for k, v in r.items()})

    # across-pair tests
    d = ps["cross_rel"] - ps["same_rel"]
    n_pos, n_neg = int((d > EPS).sum()), int((d < -EPS).sum())
    dm = ps["m1"] - ps["m9"]
    m_dec, m_inc = int((dm > EPS).sum()), int((dm < -EPS).sum())
    unit = regret.copy()
    diffs_rel, diffs_abs = [], []
    for grp, g in unit.groupby("group", sort=False):
        seeds = sorted(g["eval_seed"].unique())
        for t in seeds:
            gt = g[g["eval_seed"] == t]
            s_r = gt.loc[gt["sel_seed"] == t, "regret_rel_pct"].iloc[0]
            s_a = gt.loc[gt["sel_seed"] == t, "regret_abs"].iloc[0]
            diffs_rel.append(gt.loc[gt["sel_seed"] != t, "regret_rel_pct"].mean() - s_r)
            diffs_abs.append(gt.loc[gt["sel_seed"] != t, "regret_abs"].mean() - s_a)
    diffs_rel, diffs_abs = np.array(diffs_rel), np.array(diffs_abs)
    icc_rho = stats.spearmanr(ps["icc_test"], ps["n_distinct_winners"])
    opt_units = []
    for grp, m in means.groupby("group", sort=False):
        cfgs = sorted(m["config"].unique())
        seeds = sorted(m["seed"].unique())
        V = m.pivot(index="config", columns="seed", values="val").loc[cfgs, seeds].to_numpy()
        T = m.pivot(index="config", columns="seed", values="test").loc[cfgs, seeds].to_numpy()
        for j in range(len(seeds)):
            c = int(V[:, j].argmax())
            retr = T[c, [k for k in range(len(seeds)) if k != j]].mean()
            opt_units.append(100.0 * (T[c, j] - retr) / retr)
    tests = [
        {"test": "sign_cross_gt_same", "n_pos": n_pos, "n_neg": n_neg,
         "n_ties": int(len(d) - n_pos - n_neg),
         "p": stats.binomtest(n_pos, n_pos + n_neg, 0.5, alternative="greater").pvalue},
        {"test": "sign_m9_lt_m1", "n_pos": m_dec, "n_neg": m_inc,
         "n_ties": int(len(dm) - m_dec - m_inc),
         "p": stats.binomtest(m_dec, m_dec + m_inc, 0.5, alternative="greater").pvalue},
        {"test": "pooled_wilcoxon_rel", "n_pos": int((diffs_rel > 0).sum()),
         "n_neg": int((diffs_rel < 0).sum()), "n_ties": int((diffs_rel == 0).sum()),
         "p": dstats.wilcoxon_greater(diffs_rel, 10),
         "rank_biserial": dstats.wilcoxon_rank_biserial(diffs_rel, 10)},
        {"test": "pooled_wilcoxon_abs", "n_pos": int((diffs_abs > 0).sum()),
         "n_neg": int((diffs_abs < 0).sum()), "n_ties": int((diffs_abs == 0).sum()),
         "p": dstats.wilcoxon_greater(diffs_abs, 10),
         "rank_biserial": dstats.wilcoxon_rank_biserial(diffs_abs, 10)},
        {"test": "perm_holm_significant_rel", "n_pos": int((ps["perm_p_rel_holm"] < 0.05).sum()),
         "n_neg": "", "n_ties": "", "p": ""},
        {"test": "perm_unadjusted_significant_rel", "n_pos": int((ps["perm_p_rel"] < 0.05).sum()),
         "n_neg": "", "n_ties": "", "p": ""},
        {"test": "spearman_icc_vs_distinct_winners", "n_pos": len(ps), "n_neg": "", "n_ties": "",
         "p": icc_rho.pvalue, "value": icc_rho.statistic},
        {"test": "val_eq_test_total", "n_pos": "", "n_neg": "", "n_ties": "", "p": "",
         "value": int(ps["val_eq_test"].sum()), "reference": float(ps["chance_val_eq_test"].sum())},
        {"test": "optimism_rel_over_units", "n_pos": len(opt_units), "n_neg": "", "n_ties": "",
         "p": "", "value": float(np.mean(opt_units)), "median": float(np.median(opt_units))},
        {"test": "test_rule_above_m9_pairs", "n_pos": int(ps["test_rule_above_m9"].sum()),
         "n_neg": "", "n_ties": "", "p": ""},
    ]

    # model-level flips within a family and dataset
    flips = []
    for dataset in DATASET_ORDER:
        for a, b in FAMILIES:
            ga = means[(means["model"] == a) & (means["dataset"] == dataset)]
            gb = means[(means["model"] == b) & (means["dataset"] == dataset)]
            seeds = sorted(ga["seed"].unique())
            best = {}
            for name, gg in ((a, ga), (b, gb)):
                for s in seeds:
                    x = gg[gg["seed"] == s]
                    c = x.loc[x["val"].idxmax(), "config"]
                    best[(name, s)] = float(x.loc[x["config"] == c, "test"].iloc[0])
            same_seed = sum(best[(a, s)] > best[(b, s)] for s in seeds)
            combos = sum(best[(a, sa)] > best[(b, sb)] for sa in seeds for sb in seeds)
            flips.append({"dataset": dataset, "model_a": a, "model_b": b,
                          "a_wins_same_seed": same_seed, "n_seeds": len(seeds),
                          "a_wins_seed_combinations": combos, "n_combinations": len(seeds) ** 2})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ps.to_csv(OUT_DIR / "pair_summary.csv", index=False)
    for path, rows in ((OUT_DIR / "dataset_summary.csv", ds_rows), (OUT_DIR / "tests.csv", tests),
                       (OUT_DIR / "model_flips.csv", flips)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    for r in ds_rows:
        print(r)
    for r in tests:
        print(r)
    for r in flips:
        print(r)
    _ = per_seed
    return 0


if __name__ == "__main__":
    sys.exit(main())
