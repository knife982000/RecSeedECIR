#!/usr/bin/env python3
"""Classify users into Niche / Diverse / Blockbuster-focused groups.

Methodology from Abdollahpouri, Mansoury, Burke & Mobasher, "The Unfairness
of Popularity Bias in Recommendation" (RMSE @ RecSys 2019,
https://ceur-ws.org/Vol-2440/paper4.pdf):

- Item popularity phi(i) = (# users who interacted with item i) / (# users).
- An item is "popular" if it is among the top 20% of items by phi(i).
- For each user, popular_ratio = (# popular items in profile) / (profile size).
- Users are ranked by popular_ratio:
    - Niche (N): bottom 20%
    - Blockbuster-focused (B): top 20%
    - Diverse (D): the remaining 60%

The analysis is restricted to the **test split** of each evaluation protocol
(not train/valid), loaded through RecBole's own Dataset/data_preparation
pipeline so that splitting (eval_args) exactly matches what run_seeds.py
uses. Since a dataset can have several protocols in dataset_conf/ (e.g.
`ml-1m_to-user.yaml`, `ml-1m_to-user_8_1_1.yaml`), every *.yaml file is
processed independently and written to its own output file. Note that for
leave-one-out protocols (`to-user`) the test split has exactly one
interaction per user, which makes popular_ratio degenerate (0 or 1); the
classification is more informative for ratio-split protocols (`*_8_1_1`).

Must run inside the recseed.sif container with cwd=/opt/RecBole (matching
run_seeds.py's convention), so that relative `data_path` entries in the
dataset_conf YAMLs (e.g. ml-100k's `recbole/dataset_example`) resolve
correctly. Pass absolute paths for --dataset-conf-dir and --out-dir.

Usage:
    singularity exec --nv --bind "$(pwd)":/proj --pwd /opt/RecBole recseed.sif \\
        python /proj/analyze_user_groups.py \\
            --dataset-conf-dir /proj/dataset_conf --out-dir /proj/user_groups

    # restrict to specific dataset_conf files (by stem)
    singularity exec --nv --bind "$(pwd)":/proj --pwd /opt/RecBole recseed.sif \\
        python /proj/analyze_user_groups.py \\
            --dataset-conf-dir /proj/dataset_conf --out-dir /proj/user_groups \\
            --configs ml-1m_to-user
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from recbole.config import Config
from recbole.data import create_dataset, data_preparation

TOP_PCT = 0.2
PLACEHOLDER_MODEL = "BPR"  # arbitrary; only eval_args (not the model) drive splitting


def load_test_interactions(dsname: str, conf_path: Path) -> pd.DataFrame:
    config = Config(model=PLACEHOLDER_MODEL, dataset=dsname, config_file_list=[str(conf_path)])
    dataset = create_dataset(config)
    _, _, test_data = data_preparation(config, dataset)
    tds = test_data.dataset

    uid_field, iid_field = tds.uid_field, tds.iid_field
    uid_tokens = tds.field2id_token[uid_field]
    iid_tokens = tds.field2id_token[iid_field]

    user_internal = tds.inter_feat[uid_field].numpy()
    item_internal = tds.inter_feat[iid_field].numpy()

    df = pd.DataFrame({
        "user": uid_tokens[user_internal],
        "item": iid_tokens[item_internal],
    })
    return df.drop_duplicates()  # profile = set of distinct items


def classify(df: pd.DataFrame) -> dict:
    n_users = df["user"].nunique()

    item_popularity = df["item"].value_counts() / n_users
    n_popular = max(1, round(TOP_PCT * len(item_popularity)))
    popular_items = set(item_popularity.nlargest(n_popular).index)

    df = df.copy()
    df["is_popular"] = df["item"].isin(popular_items)
    grouped = df.groupby("user")["is_popular"]
    profile_size = grouped.size()
    popular_count = grouped.sum()
    popular_ratio = (popular_count / profile_size).sort_values(kind="mergesort")

    n = len(popular_ratio)
    n_niche = max(1, round(TOP_PCT * n))
    n_block = max(1, round(TOP_PCT * n))
    niche_users = set(popular_ratio.index[:n_niche])
    blockbuster_users = set(popular_ratio.index[-n_block:])

    def group_for(uid: str) -> str:
        if uid in niche_users:
            return "Niche"
        if uid in blockbuster_users:
            return "Blockbuster-focused"
        return "Diverse"

    group_counts = {"Niche": 0, "Diverse": 0, "Blockbuster-focused": 0}
    users = {}
    for uid, size in profile_size.items():
        group = group_for(uid)
        group_counts[group] += 1
        users[str(uid)] = {
            "group": group,
            "profile_size": int(size),
            "popular_ratio": round(float(popular_ratio[uid]), 6),
        }

    return {
        "n_users": int(n_users),
        "n_items": int(len(item_popularity)),
        "n_popular_items": int(n_popular),
        "popularity_top_pct": TOP_PCT,
        "niche_ratio_cutoff": round(float(popular_ratio.iloc[n_niche - 1]), 6),
        "blockbuster_ratio_cutoff": round(float(popular_ratio.iloc[-n_block]), 6),
        "group_counts": group_counts,
        "users": users,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-conf-dir", default="dataset_conf")
    parser.add_argument("--out-dir", default="user_groups")
    parser.add_argument(
        "--configs", nargs="*", default=None,
        help="Only process these dataset_conf stems (default: all *.yaml found)",
    )
    args = parser.parse_args()

    conf_dir = Path(args.dataset_conf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for conf_path in sorted(conf_dir.glob("*.yaml")):
        stem = conf_path.stem
        if args.configs and stem not in args.configs:
            continue
        dsname, confname = stem.split("_", 1)

        print(f"[{stem}] loading test split for dataset={dsname} via {conf_path} ...")
        df = load_test_interactions(dsname, conf_path)
        result = classify(df)
        result = {"dataset": dsname, "protocol": confname, "split": "test", **result}

        out_path = out_dir / f"{stem}.json"
        out_path.write_text(json.dumps(result, indent=2))

        gc = result["group_counts"]
        print(
            f"[{stem}] n_users={result['n_users']} n_items={result['n_items']} "
            f"Niche={gc['Niche']} Diverse={gc['Diverse']} "
            f"Blockbuster-focused={gc['Blockbuster-focused']}"
        )
        print(f"[{stem}] wrote {out_path}")


if __name__ == "__main__":
    main()
