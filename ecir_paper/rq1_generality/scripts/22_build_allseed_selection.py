#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/22_build_allseed_selection.py — regret of two selection rules
that use the validation results of all ten seeds, next to same-seed selection.

For every group and every test seed t (relative regret against seed t's own test oracle, the same
definition as crossregret_test.py and 13_build_multiseed_selection.py):
  best_conf_seed / same_seed  configuration with the best validation nDCG@10 on seed t itself,
                              and its regret on seed t (the diagonal of the regret matrix);
  best_conf_1 / regret_1      rule 1: the configuration with the best MEAN validation nDCG@10
                              over all ten seeds;
  best_conf_2 / regret_2      rule 2: the MODE of the ten per-seed validation winners; a tie
                              between modes is broken by the mean validation nDCG@10 over all
                              ten seeds.
Both rules use all ten seeds, including t, so best_conf_1 and best_conf_2 are the same for every
test seed of a group; only their regret changes.

Reads 11_build_config_seed_means.py's config_seed_means.csv (full-precision means).

Output (ecir_paper/rq1_generality/output/allseed_selection/):
  allseed_selection.csv   model, dataset, test_seed, best_conf_seed, best_conf_1, best_conf_2,
                          same_seed, regret_1, regret_2 (regret in % of seed t's test oracle)
  allseed_selection_summary.csv
                          one row per model-dataset pair, per dataset (model = "all") and over
                          everything (model = dataset = "all"): n and the mean and sample SD
                          (ddof = 1) over test seeds of same_seed, regret_1, regret_2, and a
                          one-sided Welch t-test from those summary statistics for each rule k,
                          H1: mean(same_seed) < mean(regret_k) (alpha = 0.05, no correction for
                          multiple comparisons): diff_k = same - regret_k, se_k, t_k, df_k, p_k,
                          significant_k (all NaN when both SDs are zero)

Usage:
    python3 22_build_allseed_selection.py
    python3 22_build_allseed_selection.py --force
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global IN_PATH, OUT_DIR
    IN_PATH = cfg.out_dir("rq1") / "seed_means" / "config_seed_means.csv"
    OUT_DIR = cfg.out_dir("rq1") / "allseed_selection"


_bind_paths(cfgmod.load())


def welch_ttest_from_summary(
    mean1, sd1, n1,
    mean2, sd2, n2,
    alpha=0.05,
    difference=0.0,
    alternative="two-sided",
):
    """
    Welch's two-sample t-test from summary statistics.

    H0: mean1 - mean2 = difference

    Parameters
    ----------
    mean1, mean2 : float
        Sample means.
    sd1, sd2 : float
        Sample standard deviations.
    n1, n2 : int
        Sample sizes.
    alpha : float
        Significance level.
    difference : float
        Expected difference under H0.
        Use 0 for testing equal means.
    alternative : {"two-sided", "less", "greater"}
        Alternative hypothesis.

    Returns
    -------
    dict
        t-statistic, degrees of freedom, p-value,
        standard error, mean difference, and confidence interval.
    """
    from scipy import stats

    if n1 < 2 or n2 < 2:
        raise ValueError("Both sample sizes must be >= 2.")
    if sd1 < 0 or sd2 < 0:
        raise ValueError("Standard deviations must be >= 0.")

    # Difference between sample means
    mean_diff = mean1 - mean2

    # Standard error
    se = math.sqrt(sd1**2 / n1 + sd2**2 / n2)

    if se == 0:
        raise ValueError("Standard error is zero.")

    # Welch t-statistic
    t_stat = (mean_diff - difference) / se

    # Welch-Satterthwaite degrees of freedom
    numerator = (sd1**2 / n1 + sd2**2 / n2) ** 2

    denominator = (
        (sd1**2 / n1) ** 2 / (n1 - 1)
        + (sd2**2 / n2) ** 2 / (n2 - 1)
    )

    df = numerator / denominator

    # p-value
    if alternative == "two-sided":
        p_value = 2 * stats.t.sf(abs(t_stat), df)

    elif alternative == "greater":
        p_value = stats.t.sf(t_stat, df)

    elif alternative == "less":
        p_value = stats.t.cdf(t_stat, df)

    else:
        raise ValueError(
            "alternative must be 'two-sided', 'greater', or 'less'"
        )

    # Confidence interval
    if alternative == "two-sided":
        critical = stats.t.ppf(1 - alpha / 2, df)
        ci_low = mean_diff - critical * se
        ci_high = mean_diff + critical * se
    else:
        ci_low = None
        ci_high = None

    return {
        "mean_difference": mean_diff,
        "standard_error": se,
        "t_statistic": t_stat,
        "degrees_of_freedom": df,
        "p_value": p_value,
        "significant": p_value < alpha,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def _group_rows(model: str, dataset: str, rows: list) -> list:
    import numpy as np
    configs = sorted({r["config"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    V = np.full((len(configs), len(seeds)), np.nan)
    T = np.full((len(configs), len(seeds)), np.nan)
    for r in rows:
        i, j = configs.index(r["config"]), seeds.index(int(r["seed"]))
        V[i, j], T[i, j] = float(r["val"]), float(r["test"])
    oracle = T.max(axis=0)

    def rel(c, j):
        return 100.0 * (oracle[j] - T[c, j]) / oracle[j] if oracle[j] > 0 else 0.0

    val_mean = V.mean(axis=1)
    c1 = int(val_mean.argmax())
    winners = Counter(int(V[:, j].argmax()) for j in range(len(seeds)))
    top = max(winners.values())
    modes = [c for c, n in winners.items() if n == top]
    c2 = max(modes, key=lambda c: val_mean[c])

    out = []
    for j, t in enumerate(seeds):
        cs = int(V[:, j].argmax())
        out.append({"model": model, "dataset": dataset, "test_seed": t,
                    "best_conf_seed": configs[cs], "best_conf_1": configs[c1],
                    "best_conf_2": configs[c2], "same_seed": rel(cs, j),
                    "regret_1": rel(c1, j), "regret_2": rel(c2, j)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    out_path = OUT_DIR / "allseed_selection.csv"
    sum_path = OUT_DIR / "allseed_selection_summary.csv"
    if skip.already_done(out_path, sum_path, force=args.force):
        print(f"22_build_allseed_selection.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "scipy"], cfg)
    import numpy as np

    with open(IN_PATH) as f:
        means = list(csv.DictReader(f))
    out_rows = []
    for (model, dataset, protocol) in cfgmod.discover_groups(cfg):
        group = cfgmod.group_name(model, dataset, protocol)
        rows = [r for r in means if r["group"] == group]
        if rows:
            out_rows += _group_rows(model, dataset, rows)

    def _summary(model, dataset, g):
        row = {"model": model, "dataset": dataset, "n": len(g)}
        for c in ("same_seed", "regret_1", "regret_2"):
            v = np.array([r[c] for r in g])
            row[f"{c}_mean"], row[f"{c}_std"] = float(v.mean()), float(v.std(ddof=1))
        n = row["n"]
        for k in (1, 2):
            # H1: same-seed regret < rule-k regret (one-sided Welch, no multiplicity correction)
            try:
                res = welch_ttest_from_summary(
                    row["same_seed_mean"], row["same_seed_std"], n,
                    row[f"regret_{k}_mean"], row[f"regret_{k}_std"], n,
                    alpha=0.05, alternative="less")
                row.update({f"diff_{k}": res["mean_difference"], f"se_{k}": res["standard_error"],
                            f"t_{k}": res["t_statistic"], f"df_{k}": res["degrees_of_freedom"],
                            f"p_{k}": float(res["p_value"]),
                            f"significant_{k}": bool(res["significant"])})
            except ValueError:  # both SDs zero
                row.update({f"diff_{k}": row["same_seed_mean"] - row[f"regret_{k}_mean"],
                            f"se_{k}": 0.0, f"t_{k}": math.nan, f"df_{k}": math.nan,
                            f"p_{k}": math.nan, f"significant_{k}": math.nan})
        return row

    summary = [_summary(m, d, [r for r in out_rows if (r["model"], r["dataset"]) == (m, d)])
               for (m, d) in dict.fromkeys((r["model"], r["dataset"]) for r in out_rows)]
    summary += [_summary("all", d, [r for r in out_rows if r["dataset"] == d])
                for d in dict.fromkeys(r["dataset"] for r in out_rows)]
    summary.append(_summary("all", "all", out_rows))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((out_path, out_rows), (sum_path, summary)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    for r in summary:
        print(f"{r['model']:9s} {r['dataset']:18s} "
              f"same={r['same_seed_mean']:6.2f}±{r['same_seed_std']:5.2f} "
              f"r1={r['regret_1_mean']:6.2f}±{r['regret_1_std']:5.2f} "
              f"r2={r['regret_2_mean']:6.2f}±{r['regret_2_std']:5.2f} "
              f"p1={r['p_1']:.4f} p2={r['p_2']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
