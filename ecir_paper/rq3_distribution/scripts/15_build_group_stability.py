#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/15_build_group_stability.py — do users with more mainstream
training profiles receive more stable top-10 lists across training seeds, once profile size is
controlled for?

Inputs:
  ecir_paper/rq2_mechanism/output/list_pass/per_user/{group}.csv.gz   per-user list stability
      (Jaccard@10 between the lists of two seeds, mean over the 45 seed pairs and over all
      configurations of the grid; last list per user for SASRec/BERT4Rec)
  ecir_paper/rq3_distribution/output/train_groups/{dataset}_train_groups.csv   training-profile
      covariates and groups (13_build_training_profile_groups.py): n_train, mean_lc (mean of
      log10(1 + n_i) over the user's training interactions), group (tie seed 0), group_seed1
Scope: the eight pairs of ML-1M (all users) and Steam (users with >= 5 training interactions).

Continuous analysis (primary): per pair, the partial Spearman correlation between stability and
mean_lc controlling for log10(1 + n_train) (Pearson correlation of the ranks with the rank of the
control partialled out), with a 95% user-bootstrap interval (1,000 resamples) and the raw
Spearman correlations with mean_lc and with log profile size; across pairs, an exact two-sided
sign test.
Group analysis (descriptive): mean stability per group; the Blockbuster-focused minus Niche,
Blockbuster-focused minus Diverse and Diverse minus Niche gaps, raw and within quintiles of
training-profile size (the quintile gaps are averaged with weights min(n_a, n_b)); the number of
quintiles with a positive gap; sign tests across pairs; the same gaps for tie seed 1.

Output (ecir_paper/rq3_distribution/output/group_stability/):
  stability_partial.csv      per pair: n, partial rho, CI, raw rhos
  stability_groups.csv       per pair and grouping: group means and raw/stratified gaps
  stability_tests.csv        sign tests across pairs

Usage:
    python3 15_build_group_stability.py [--boot 1000] [--seed 2027] [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global PER_USER, GROUPS_DIR, OUT_DIR
    PER_USER = cfg.out_dir("rq2") / "list_pass" / "per_user"
    GROUPS_DIR = cfg.out_dir("rq3") / "train_groups"
    OUT_DIR = cfg.out_dir("rq3") / "group_stability"


_bind_paths(cfgmod.load())

DATASETS = ["ml-1m", "steam-merged"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
GAPS = [("blockbuster_focused", "niche"), ("blockbuster_focused", "diverse"), ("diverse", "niche")]


def _partial_rank_corr(x, y, z) -> float:
    import numpy as np
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    c = np.corrcoef(np.vstack([rx, ry, rz]))
    rxy, rxz, ryz = c[0, 1], c[0, 2], c[1, 2]
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / n for n in ("stability_partial.csv", "stability_groups.csv",
                                  "stability_tests.csv")]
    if skip.already_done(*outs, force=args.force):
        print(f"15_build_group_stability.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    import pandas as pd
    from scipy import stats

    protocol = cfg.coverage["protocol"]
    rng = np.random.default_rng(args.seed)
    partial, groups_rows = [], []
    for dataset in DATASETS:
        g = pd.read_csv(GROUPS_DIR / f"{dataset}_train_groups.csv", dtype={"user_id": str})
        g["log_n"] = np.log10(1 + g["n_train"])
        g["size_q"] = pd.qcut(g["n_train"].rank(method="first"), 5, labels=False)
        for model in MODEL_ORDER:
            group = cfgmod.group_name(model, dataset, protocol)
            pu = pd.read_csv(PER_USER / f"{group}.csv.gz", dtype={"user_id": str})
            df = g.merge(pu[["user_id", "jaccard"]], on="user_id", how="inner")
            assert len(df) == len(g), (group, len(df), len(g))
            x, y, z = df["jaccard"].to_numpy(), df["mean_lc"].to_numpy(), df["log_n"].to_numpy()
            obs = _partial_rank_corr(x, y, z)
            boot = []
            for _ in range(args.boot):
                i = rng.integers(0, len(df), len(df))
                boot.append(_partial_rank_corr(x[i], y[i], z[i]))
            partial.append({"model": model, "dataset": dataset, "n_users": len(df),
                            "partial_rho": obs, "ci_lo": float(np.percentile(boot, 2.5)),
                            "ci_hi": float(np.percentile(boot, 97.5)),
                            "rho_lc": float(stats.spearmanr(x, y).statistic),
                            "rho_size": float(stats.spearmanr(x, z).statistic),
                            "rho_lc_size": float(stats.spearmanr(y, z).statistic)})
            print(partial[-1])
            for gcol, gname in (("group", "tie_seed0"), ("group_seed1", "tie_seed1")):
                row = {"model": model, "dataset": dataset, "grouping": gname}
                for seg in ("niche", "diverse", "blockbuster_focused"):
                    row[f"mean_{seg}"] = float(df.loc[df[gcol] == seg, "jaccard"].mean())
                    row[f"median_n_train_{seg}"] = float(df.loc[df[gcol] == seg, "n_train"].median())
                for a, b in GAPS:
                    key = f"{a[:5]}_minus_{b[:5]}"
                    row[f"{key}_raw"] = row[f"mean_{a}"] - row[f"mean_{b}"]
                    diffs, weights = [], []
                    for q, sub in df.groupby("size_q"):
                        na, nb = int((sub[gcol] == a).sum()), int((sub[gcol] == b).sum())
                        if na and nb:
                            diffs.append(sub.loc[sub[gcol] == a, "jaccard"].mean()
                                         - sub.loc[sub[gcol] == b, "jaccard"].mean())
                            weights.append(min(na, nb))
                    row[f"{key}_strat"] = float(np.average(diffs, weights=weights)) if diffs else np.nan
                    row[f"{key}_n_q"] = len(diffs)
                    row[f"{key}_q_pos"] = int(sum(d > 0 for d in diffs))
                groups_rows.append(row)

    pr = pd.DataFrame(partial)
    gr = pd.DataFrame(groups_rows)
    tests = []
    pos, neg = int((pr["partial_rho"] > 0).sum()), int((pr["partial_rho"] < 0).sum())
    tests.append({"grouping": "continuous", "measure": "partial_rho", "n_pos": pos, "n_neg": neg,
                  "sign_p_two_sided": stats.binomtest(pos, pos + neg, 0.5).pvalue,
                  "min": float(pr["partial_rho"].min()), "max": float(pr["partial_rho"].max()),
                  "n_ci_above_0": int((pr["ci_lo"] > 0).sum())})
    for gname in ("tie_seed0", "tie_seed1"):
        sub = gr[gr["grouping"] == gname]
        for a, b in GAPS:
            key = f"{a[:5]}_minus_{b[:5]}"
            for kind in ("raw", "strat"):
                d = sub[f"{key}_{kind}"]
                pos, neg = int((d > 0).sum()), int((d < 0).sum())
                tests.append({"grouping": gname, "measure": f"{key}_{kind}", "n_pos": pos,
                              "n_neg": neg,
                              "sign_p_two_sided": stats.binomtest(pos, pos + neg, 0.5).pvalue,
                              "min": float(d.min()), "max": float(d.max()),
                              "median": float(d.median())})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pr.to_csv(OUT_DIR / "stability_partial.csv", index=False)
    gr.to_csv(OUT_DIR / "stability_groups.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT_DIR / "stability_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(tests).to_string())
    print(gr[gr["grouping"] == "tie_seed0"].round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
