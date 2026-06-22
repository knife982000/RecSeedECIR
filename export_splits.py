#!/usr/bin/env python3
"""
Export ml-100k train / valid / test splits to CSV using RecBole's dataset loader.

The splits and evaluation protocol are read from dataset_conf/ml-100k_to-user.yaml
(time-ordered leave-one-out, uni100 eval mode, dataset_seed=42).

Outputs:
  splits/ml-100k_train.csv   — all training interactions
  splits/ml-100k_valid.csv   — validation positive interactions (ground truth)
  splits/ml-100k_test.csv    — test positive interactions (ground truth)

Each CSV has columns: user_id, item_id, plus any extra fields present in the
.inter file (e.g. rating, timestamp).

Usage (inside the Singularity container):
    python export_splits.py [--dataset-seed 42] [--out-dir splits]
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed


MODEL = "BPR"  # only used to satisfy Config; does not affect dataset loading


def inter_to_df(inter_feat, id2user, id2item, user_field, item_field):
    """Convert a RecBole Interaction object to a pandas DataFrame."""
    rows = {}
    for col in inter_feat.columns:
        tensor = inter_feat[col].cpu().numpy()
        if col == user_field:
            rows["user_id"] = [id2user[i] for i in tensor]
        elif col == item_field:
            rows["item_id"] = [id2item[i] for i in tensor]
        else:
            rows[col] = tensor
    df = pd.DataFrame(rows)
    # Put user_id and item_id first
    front = ["user_id", "item_id"]
    rest  = [c for c in df.columns if c not in front]
    return df[front + rest]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ml-100k",
                    help="RecBole dataset name (default: ml-100k)")
    ap.add_argument("--config", default="dataset_conf/ml-100k_to-user.yaml",
                    metavar="YAML", help="Dataset config file")
    ap.add_argument("--dataset-seed", type=int, default=42,
                    help="Seed used for dataset splitting (default: 42)")
    ap.add_argument("--out-dir", default="splits", metavar="DIR",
                    help="Output directory (default: splits)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = Config(
        model=MODEL,
        dataset=args.dataset,
        config_file_list=[args.config],
    )

    init_seed(args.dataset_seed, config["reproducibility"])

    print(f"Loading dataset '{args.dataset}' with seed {args.dataset_seed} ...")
    dataset_obj = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset_obj)

    user_field = config["USER_ID_FIELD"]
    item_field = config["ITEM_ID_FIELD"]
    id2user = dataset_obj.field2id_token[user_field]
    id2item = dataset_obj.field2id_token[item_field]

    splits = {
        "train": train_data._dataset.inter_feat,
        "valid": valid_data._dataset.inter_feat,
        "test":  test_data._dataset.inter_feat,
    }

    for split_name, inter_feat in splits.items():
        df = inter_to_df(inter_feat, id2user, id2item, user_field, item_field)
        out_path = out_dir / f"{args.dataset}_{split_name}.csv"
        df.to_csv(out_path, index=False)
        print(f"  {split_name:5s}: {len(df):6,} rows  →  {out_path}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
