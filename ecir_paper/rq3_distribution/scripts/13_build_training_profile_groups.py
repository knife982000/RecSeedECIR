#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/13_build_training_profile_groups.py — Niche / Diverse /
Blockbuster-focused user groups (Abdollahpouri et al., UMAP 2019 workshop definition) built from
the TRAINING split, replacing user_groups/*.json (analyze_user_groups.py), which were computed on
the test split.

Definition (per dataset; training split of the per-user protocol, reconstructed and verified by
ecir_paper/rq1_generality/scripts/15_build_training_split.py):
  popular items   the top 20% of the items that occur in the training split, ranked by their
                  number of training interactions; items tied with the last one at the cut-off
                  are also popular (the realised share is reported);
  popular share   the share of a user's training interactions whose item is popular;
  groups          users ranked by popular share; the bottom 20% are Niche, the top 20%
                  Blockbuster-focused, the rest Diverse. Users with equal shares are ordered at
                  random (numpy default_rng(tie_seed)); tie_seed 0 is the primary grouping and
                  tie_seed 1 a sensitivity grouping.
Scope (the users the group comparison can support):
  ml-1m               all evaluated users (every user has >= 16 training interactions);
  steam-merged        evaluated users with >= 5 training interactions (74.6% of Steam's test users
                      have a single training interaction, whose share can only be 0 or 1);
  Amazon-All-Beauty   excluded: 93.2% of its test users have one training interaction and only
                      681 have >= 5; only its counts are written to the summary.
All users in scope are evaluated by all four models (they have >= 3 interactions), so the groups
are the same for both protocols; for SASRec/BERT4Rec each user contributes one or more test
predictions (counted in the summary).

Also written per user: mean_lc = mean of log10(1 + n_i) over the user's training interactions
(n_i = training interactions of item i), the continuous popularity measure used by
15_build_group_stability.py.

Output (ecir_paper/rq3_distribution/output/train_groups/):
  {dataset}_train_groups.csv   user_id, n_train, popular_share, mean_lc, group (tie_seed 0),
                               group_seed1 (tie_seed 1), n_test_pred_seq
  train_groups_summary.csv     per dataset and group: users, median/mean training profile,
                               popular-share range, users tied at the cut-offs, sequential test
                               predictions, realised popular-item share and cut-offs, and the
                               share of in-scope users whose training interactions are all (none)
                               on popular items

Usage:
    python3 13_build_training_profile_groups.py
    python3 13_build_training_profile_groups.py --force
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
    global SPLIT_DIR, OUT_DIR
    SPLIT_DIR = cfg.out_dir("rq1") / "training_split"
    OUT_DIR = cfg.out_dir("rq3") / "train_groups"


_bind_paths(cfgmod.load())

SCOPE = {"ml-1m": 0, "steam-merged": 5}          # dataset -> minimum training interactions
EXCLUDED = ["Amazon-All-Beauty"]
TIE_SEEDS = (0, 1)
SHARE = 0.2


def _assign(ratio, tie_seed: int):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(tie_seed)
    key = rng.random(len(ratio))
    order = pd.DataFrame({"r": ratio.to_numpy(), "k": key}, index=ratio.index).sort_values(["r", "k"])
    n = len(order)
    k = int(round(SHARE * n))
    grp = pd.Series("diverse", index=order.index)
    grp.iloc[:k] = "niche"
    grp.iloc[n - k:] = "blockbuster_focused"
    return grp.reindex(ratio.index), order["r"].iloc[k - 1], order["r"].iloc[n - k]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / f"{d}_train_groups.csv" for d in SCOPE] + [OUT_DIR / "train_groups_summary.csv"]
    if skip.already_done(*outs, force=args.force):
        print(f"13_build_training_profile_groups.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas"], cfg)
    import numpy as np
    import pandas as pd

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for dataset, min_train in SCOPE.items():
        df = pd.read_csv(SPLIT_DIR / f"{dataset}_split.csv.gz", dtype={"user_id": str,
                                                                      "item_id": str})
        train = df[df["split_general"] == "train"]
        counts = train.groupby("item_id").size().sort_values(ascending=False)
        k_items = int(round(SHARE * len(counts)))
        cutoff = counts.iloc[k_items - 1]
        popular = set(counts.index[counts >= cutoff])
        lc = np.log10(1 + counts)
        users = pd.read_csv(SPLIT_DIR / f"{dataset}_user_counts.csv", dtype={"user_id": str}
                            ).set_index("user_id")
        scope = users[(users["n_test_general"] > 0) & (users["n_train_general"] >= min_train)
                      & (users["n_test_seq"] > 0)].index
        tr = train[train["user_id"].isin(set(scope))].copy()
        tr["pop"] = tr["item_id"].isin(popular)
        tr["lc"] = tr["item_id"].map(lc)
        per = tr.groupby("user_id").agg(n_train=("pop", "size"), popular_share=("pop", "mean"),
                                        mean_lc=("lc", "mean"))
        per["n_test_pred_seq"] = users["n_test_seq"].reindex(per.index)
        cuts = {}
        for seed in TIE_SEEDS:
            grp, lo, hi = _assign(per["popular_share"], seed)
            per["group" if seed == 0 else f"group_seed{seed}"] = grp
            cuts[seed] = (lo, hi)
        per.reset_index().to_csv(OUT_DIR / f"{dataset}_train_groups.csv", index=False)
        lo, hi = cuts[0]
        for g in ("niche", "diverse", "blockbuster_focused"):
            sub = per[per["group"] == g]
            summary.append({
                "dataset": dataset, "min_train": min_train, "group": g, "users": len(sub),
                "median_train": float(sub["n_train"].median()),
                "mean_train": float(sub["n_train"].mean()),
                "share_min": float(sub["popular_share"].min()),
                "share_max": float(sub["popular_share"].max()),
                "median_mean_lc": float(sub["mean_lc"].median()),
                "users_tied_low_cutoff": int((sub["popular_share"] == lo).sum()),
                "users_tied_high_cutoff": int((sub["popular_share"] == hi).sum()),
                "seq_test_predictions": int(sub["n_test_pred_seq"].sum()),
                "agree_with_seed1": float((sub["group"] == sub["group_seed1"]).mean()),
                "n_scope_users": len(per), "n_items_train": len(counts),
                "n_popular_items": len(popular),
                "popular_item_share": len(popular) / len(counts),
                "popular_interaction_share": float(counts[counts >= cutoff].sum() / counts.sum()),
                "scope_share_only_popular": float((per["popular_share"] == 1.0).mean()),
                "scope_share_no_popular": float((per["popular_share"] == 0.0).mean()),
                "scope_median_train": float(per["n_train"].median()),
                "niche_cutoff": float(lo), "blockbuster_cutoff": float(hi)})
            print(summary[-1])
        del df, train, tr
    for dataset in EXCLUDED:
        users = pd.read_csv(SPLIT_DIR / f"{dataset}_user_counts.csv", dtype={"user_id": str})
        test = users[users["n_test_general"] > 0]
        summary.append({"dataset": dataset, "min_train": "", "group": "excluded",
                        "users": len(test), "median_train": float(test["n_train_general"].median()),
                        "mean_train": float(test["n_train_general"].mean()),
                        "share_one_train": float((test["n_train_general"] == 1).mean()),
                        "users_train_ge5": int((test["n_train_general"] >= 5).sum())})
        print(summary[-1])

    keys = list(dict.fromkeys(k for r in summary for k in r))
    with open(OUT_DIR / "train_groups_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {OUT_DIR / 'train_groups_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
