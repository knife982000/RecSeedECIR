#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/15_build_rq2_tests.py — the RQ2 hypothesis tests with the user as
the unit, two-sided tests, training-split counts, and Holm's correction over the 12 model-dataset
pairs of each hypothesis; writes the paper's RQ2 table.

Inputs: per-user files of 14_build_list_pass.py (ecir_paper/rq2_mechanism/output/list_pass/per_user/)
and, for the position hypothesis only, ecir_paper/rq2_mechanism/output/h4_rank_persistence/
h4_summary.csv (per-user Wilcoxon of the rank of persistent vs. seed-unique occurrences; it does
not involve popularity, so the full-data counts of the earlier pipeline do not affect it).

Hyp. 2 (popularity, within-user form): for every user, the mean lc = log10(1 + n_i) of the distinct
  items that recur under >= 2 seeds minus that of the items recommended under one seed only, n_i =
  training interactions (averaged over the configurations where both sets exist). Two-sided
  Wilcoxon signed-rank test over users, matched-pairs rank-biserial r_rb = (W+ - W-) / (W+ + W-),
  zero differences dropped. Comparing items within the same user's lists removes the exposure
  confound of the item-level test (an item recommended to many users recurs for someone by
  chance) and the repetition of items across configurations.
Hyp. 5 (profile size): two-sided Spearman rho between a user's list stability (Jaccard@10, mean over
  seed pairs and configurations) and log10(1 + n_u), n_u = training interactions of the user.
  A pair counts as supported if rho >= 0.1 and Holm p < 0.05, as reversed if rho <= -0.1 and Holm
  p < 0.05, and as inconclusive otherwise.
Explanation check: rho between log10(1 + n_u) and the mean lc of the user's recommended items, and
  the partial Spearman correlation of stability and log10(1 + n_u) controlling for that mean lc.

Output (ecir_paper/rq2_mechanism/output/rq2_tests/):
  rq2_tests.csv      one row per pair with n, statistics, raw and Holm p-values, classifications
  rq2_tests_summary.csv   counts across the 12 pairs (classes; profile size vs. recommended
                          popularity: negative, Holm p < 0.05, and |rho| >= 0.1 with Holm p < 0.05)
  rq2_tests.tex      the LaTeX tabular included by the paper

Usage:
    python3 15_build_rq2_tests.py
    python3 15_build_rq2_tests.py --force
"""

from __future__ import annotations

import argparse
import csv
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
    global PER_USER, OUT_DIR
    PER_USER = cfg.out_dir("rq2") / "list_pass" / "per_user"
    OUT_DIR = cfg.out_dir("rq2") / "rq2_tests"


_bind_paths(cfgmod.load())

MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
MIN_RHO = 0.1


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _partial(x, y, z) -> float:
    import numpy as np
    from scipy.stats import rankdata
    c = np.corrcoef(np.vstack([rankdata(x), rankdata(y), rankdata(z)]))
    return float((c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    csv_path, tex_path = OUT_DIR / "rq2_tests.csv", OUT_DIR / "rq2_tests.tex"
    if skip.already_done(csv_path, tex_path, force=args.force):
        print(f"15_build_rq2_tests.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    import pandas as pd
    from scipy import stats

    protocol = cfg.coverage["protocol"]
    alpha = cfg.thresholds.get("alpha", 0.05)
    h4 = {r["group"]: r for r in csv.DictReader(open(cfg.paths["rq2_out_dir"] /
                                                     "h4_rank_persistence" / "h4_summary.csv"))}
    rows = []
    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            group = cfgmod.group_name(model, dataset, protocol)
            pu = pd.read_csv(PER_USER / f"{group}.csv.gz", dtype={"user_id": str})
            d = pu["hyp2_diff"].dropna().to_numpy()
            nz = d[d != 0]
            w = stats.wilcoxon(nz) if len(nz) else None
            log_n = np.log10(1 + pu["n_train"].to_numpy())
            rho5 = stats.spearmanr(pu["jaccard"], log_n)
            rho_pop = stats.spearmanr(log_n, pu["rec_lc"])
            rows.append({
                "group": group, "model": model, "dataset": dataset, "n_users": len(pu),
                "hyp2_n": len(d), "hyp2_n_nonzero": len(nz),
                "hyp2_median_diff": float(np.median(d)),
                "hyp2_rb": dstats.wilcoxon_rank_biserial(d, 10),
                "hyp2_p": float(w.pvalue) if w else float("nan"),
                "hyp3_rb": float(h4[group]["rank_biserial"]) if group in h4 else float("nan"),
                "hyp3_n": int(float(h4[group]["n_users"])) if group in h4 and "n_users" in h4[group]
                else "",
                "hyp5_rho": float(rho5.statistic), "hyp5_p": float(rho5.pvalue),
                "size_recpop_rho": float(rho_pop.statistic), "size_recpop_p": float(rho_pop.pvalue),
                "hyp5_partial_given_recpop": _partial(pu["jaccard"].to_numpy(), log_n,
                                                      pu["rec_lc"].to_numpy()),
                "n_train_median": float(pu["n_train"].median())})
    df = pd.DataFrame(rows)
    for col in ("hyp2_p", "hyp5_p", "size_recpop_p"):
        df[f"{col}_holm"] = dstats.holm(df[col].tolist())

    def classify(rho, p):
        if p < alpha and rho >= MIN_RHO:
            return "supported"
        if p < alpha and rho <= -MIN_RHO:
            return "reversed"
        return "inconclusive"

    df["hyp5_class"] = [classify(r, p) for r, p in zip(df["hyp5_rho"], df["hyp5_p_holm"])]
    df["hyp2_class"] = ["supported" if (p < alpha and rb > 0) else
                        ("reversed" if (p < alpha and rb < 0) else "inconclusive")
                        for rb, p in zip(df["hyp2_rb"], df["hyp2_p_holm"])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    neg = df["size_recpop_rho"] < 0
    sig = df["size_recpop_p_holm"] < alpha
    summ = [{"measure": "hyp5_class_" + k, "count": int(v)} for k, v in
            df["hyp5_class"].value_counts().items()]
    summ += [{"measure": "hyp2_class_" + k, "count": int(v)} for k, v in
             df["hyp2_class"].value_counts().items()]
    summ += [{"measure": "size_recpop_negative", "count": int(neg.sum())},
             {"measure": "size_recpop_negative_holm_lt_alpha", "count": int((neg & sig).sum())},
             {"measure": "size_recpop_negative_holm_lt_alpha_abs_ge_0.1",
              "count": int((neg & sig & (df["size_recpop_rho"].abs() >= MIN_RHO)).sum())}]
    pd.DataFrame(summ).to_csv(OUT_DIR / "rq2_tests_summary.csv", index=False)

    def num(x, digits=2):
        s = f"{x:.{digits}f}"
        return s.replace("-", "$-$") if x < 0 else f"\\phantom{{$-$}}{s}"

    mark = {"supported": "$^{+}$", "reversed": "$^{-}$", "inconclusive": "$^{\\phantom{+}}$"}
    lines = ["% auto-generated by ecir_paper/rq2_mechanism/scripts/15_build_rq2_tests.py",
             "\\begin{tabular}{@{}ll r r r r r@{}}", "\\toprule",
             " & & & \\cref{hyp:rq2_h1} & \\multicolumn{2}{c}{\\cref{hyp:rq2_h9}} & Size vs.\\ \\\\",
             "\\cmidrule(lr){4-4} \\cmidrule(lr){5-6}",
             "Model & Dataset & Users & $r_{rb}$ & $\\rho$ & partial $\\rho$ & rec.\\ pop.\\ $\\rho$ \\\\",
             "\\midrule"]
    for i, r in df.iterrows():
        first = r["dataset"] == DATASET_ORDER[0]
        if first and i > 0:
            lines.append("\\addlinespace[2pt]")
        lines.append(f"{r['model'] if first else ''} & {_stylize_dataset(r['dataset'])} & "
                     f"{int(r['n_users']):,} & {num(r['hyp2_rb'])} & "
                     f"{num(r['hyp5_rho'])}{mark[r['hyp5_class']]} & "
                     f"{num(r['hyp5_partial_given_recpop'])} & {num(r['size_recpop_rho'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    tex_path.write_text("\n".join(lines))
    print(f"wrote {csv_path}\nwrote {tex_path}")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["group"]).round(4).to_string())
    print("hyp5 classes:", df["hyp5_class"].value_counts().to_dict())
    print("hyp2 classes:", df["hyp2_class"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
