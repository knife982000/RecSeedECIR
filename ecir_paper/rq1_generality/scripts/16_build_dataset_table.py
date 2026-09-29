#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/16_build_dataset_table.py — the paper's dataset table (Table 1),
describing the data and the users that were actually evaluated, plus a non-learned most-popular
(MostPop) reference NDCG@10 for each dataset and evaluation protocol.

Inputs: 15_build_training_split.py's outputs (ecir_paper/rq1_generality/output/training_split/) and
11_build_config_seed_means.py's config_seed_means.csv (trained models' test NDCG@10).

Evaluated populations (from the verified split reconstruction):
  per-user protocol (BPR, NeuMF): a user is tested if the split gives them a test item (>= 2
    interactions) and validated if it gives them a validation item (>= 3 interactions);
  per-prediction protocol (SASRec, BERT4Rec): one prediction per test (validation) target row,
    so users need >= 3 (>= 4) interactions; the number of test predictions is given in
    parentheses (validation predictions are in dataset_table.csv).
The share of per-user test users whose training profile holds exactly one interaction is
reported because it bounds what any user-level analysis can do on Steam and Amazon.

MostPop reference, computed exactly like run_seeds.py scores the trained models:
  per-user protocol: items ranked by their number of training interactions (general split; ties
    by item id), the user's training and validation items removed from the ranking unless they
    are test items (RecBole's FullSortEvalDataLoader masks used items minus positives), NDCG@10
    against the user's distinct test items (IDCG over min(|test items|, 10)), mean over users;
  per-prediction protocol: one global top-10 by training interactions of the sequential split,
    no masking (RecBole does not mask history for sequential models), NDCG@10 of each test
    target, mean over predictions.
For every model-dataset pair the table CSV also gives the trained model's mean test NDCG@10
(over configurations and seeds) and its best configuration's mean over seeds, with flags for
pairs whose mean is at or below MostPop.

Output (ecir_paper/rq1_generality/output/dataset_table/):
  dataset_table.csv          one row per dataset with every number of the table
  mostpop_vs_models.csv      per model-dataset pair: MostPop, mean/best/worst configuration
                             NDCG@10, at_or_below_mostpop flags
  datasets_eval.tex          the LaTeX tabular included by the paper

Usage:
    python3 16_build_dataset_table.py
    python3 16_build_dataset_table.py --force
"""

from __future__ import annotations

import argparse
import csv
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
    global SPLIT_DIR, MEANS, OUT_DIR
    SPLIT_DIR = cfg.out_dir("rq1") / "training_split"
    MEANS = cfg.out_dir("rq1") / "seed_means" / "config_seed_means.csv"
    OUT_DIR = cfg.out_dir("rq1") / "dataset_table"


_bind_paths(cfgmod.load())

DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
SEQUENTIAL = {"SASRec", "BERT4Rec"}


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _mostpop_per_user(df) -> float:
    import numpy as np
    train = df[df["split_general"] == "train"]
    counts = train.groupby("item_id").size()
    ranking = sorted(counts.index, key=lambda i: (-counts[i], i))
    test = df[df["split_general"] == "test"].groupby("user_id")["item_id"].agg(set)
    seen = df[df["split_general"].isin(["train", "valid"])].groupby("user_id")["item_id"].agg(set)
    disc = 1.0 / np.log2(np.arange(2, 12))
    vals = []
    for u, pos in test.items():
        masked = seen.get(u, set()) - pos
        rec = []
        for i in ranking:
            if i not in masked:
                rec.append(i)
                if len(rec) == 10:
                    break
        dcg = sum(disc[j] for j, i in enumerate(rec) if i in pos)
        idcg = disc[:min(len(pos), 10)].sum()
        vals.append(dcg / idcg)
    return float(np.mean(vals)), len(vals)


def _mostpop_per_prediction(df) -> float:
    import numpy as np
    train = df[df["split_seq"] == "train"]
    counts = train.groupby("item_id").size()
    top = sorted(counts.index, key=lambda i: (-counts[i], i))[:10]
    rank = {i: r for r, i in enumerate(top)}
    targets = df.loc[df["split_seq"] == "test", "item_id"]
    vals = np.array([1.0 / np.log2(rank[i] + 2) if i in rank else 0.0 for i in targets])
    return float(vals.mean()), len(vals)


def _fmt_int(x) -> str:
    return f"{int(x):,}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / "dataset_table.csv", OUT_DIR / "mostpop_vs_models.csv",
            OUT_DIR / "datasets_eval.tex"]
    if skip.already_done(*outs, force=args.force):
        print(f"16_build_dataset_table.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas"], cfg)
    import pandas as pd

    summary = {r["dataset"]: r for r in csv.DictReader(open(SPLIT_DIR / "split_summary.csv"))}
    means = pd.read_csv(MEANS)
    rows, pairs = [], []
    for dataset in DATASET_ORDER:
        df = pd.read_csv(SPLIT_DIR / f"{dataset}_split.csv.gz", dtype={"user_id": str,
                                                                      "item_id": str})
        mp_user, n_user = _mostpop_per_user(df)
        mp_seq, n_seq = _mostpop_per_prediction(df)
        s = summary[dataset]
        rows.append({**s, "mostpop_ndcg_per_user": mp_user, "mostpop_n_users": n_user,
                     "mostpop_ndcg_per_prediction": mp_seq, "mostpop_n_predictions": n_seq})
        print(dataset, "MostPop per user", round(mp_user, 5), "per prediction", round(mp_seq, 5))
        for model in MODEL_ORDER:
            g = means[(means["model"] == model) & (means["dataset"] == dataset)]
            if g.empty:
                continue
            ref = mp_seq if model in SEQUENTIAL else mp_user
            cm = g.groupby("config")["test"].mean()
            pairs.append({"model": model, "dataset": dataset,
                          "protocol": "per_prediction" if model in SEQUENTIAL else "per_user",
                          "mostpop_ndcg": ref, "mean_ndcg": float(g["test"].mean()),
                          "best_config_mean_ndcg": float(cm.max()),
                          "worst_config_mean_ndcg": float(cm.min()),
                          "mean_minus_mostpop": float(g["test"].mean()) - ref,
                          "mean_at_or_below_mostpop": bool(g["test"].mean() <= ref),
                          "best_config_at_or_below_mostpop": bool(cm.max() <= ref),
                          "n_configs_mean_at_or_below": int((cm <= ref).sum()),
                          "n_configs": int(len(cm))})
        del df

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT_DIR / "dataset_table.csv", rows),
                       (OUT_DIR / "mostpop_vs_models.csv", pairs)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"wrote {path}")
    for p in pairs:
        print(f"{p['model']:8s} {p['dataset']:18s} MostPop {p['mostpop_ndcg']:.4f} "
              f"mean {p['mean_ndcg']:.4f} best {p['best_config_mean_ndcg']:.4f} "
              f"worst {p['worst_config_mean_ndcg']:.4f} "
              f"configs<=MostPop {p['n_configs_mean_at_or_below']}/{p['n_configs']}")

    lines = [
        "% auto-generated by ecir_paper/rq1_generality/scripts/16_build_dataset_table.py",
        "\\begin{tabular}{@{}l rrr l rr r c@{}}",
        "\\toprule",
        " & & & & & \\multicolumn{2}{c}{Evaluated users} & One & \\\\",
        "\\cmidrule(lr){6-7}",
        "Dataset & Users & Items & Inter. & Unit & Test & Valid. & inter.\\ (\\%)"
        " & MostPop \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(rows):
        if i:
            lines.append("\\addlinespace[2pt]")
        share = 100 * float(r["share_test_users_general_one_train"])
        lines.append(
            f"{_stylize_dataset(r['dataset'])} & {_fmt_int(r['users'])} & {_fmt_int(r['items'])} & "
            f"{_fmt_int(r['interactions'])} & user & {_fmt_int(r['test_users_general'])} & "
            f"{_fmt_int(r['valid_users_general'])} & {share:.1f} & "
            f"{r['mostpop_ndcg_per_user']:.4f} \\\\")
        lines.append(
            f" & & & & pred. & {_fmt_int(r['test_users_seq'])} "
            f"({_fmt_int(r['test_rows_seq'])}) & {_fmt_int(r['valid_users_seq'])} & "
            f"{100 * float(r['share_test_users_seq_one_train']):.1f} & "
            f"{r['mostpop_ndcg_per_prediction']:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT_DIR / "datasets_eval.tex").write_text("\n".join(lines))
    print(f"wrote {OUT_DIR / 'datasets_eval.tex'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
