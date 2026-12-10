#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/15_build_training_split.py — reconstructs, for every dataset, the
per-user chronological 80/10/10 split that RecBole built for the experiments, for both evaluation
protocols, and verifies it against the ground-truth files stored by run_seeds.py.

RecBole (the pinned fork in recseed.sif, recbole/data/dataset/dataset.py) builds the split as
follows, and this script repeats every step:
  1. load the .inter file in file order (dataset_conf/{dataset}_{protocol}.yaml names the user,
     item and time fields; no filtering is configured, so no row is dropped);
  2. convert the time field to float32 (torch.FloatTensor) and sort all rows with a STABLE sort on
     it (Interaction.sort -> np.argsort(kind="stable")), so equal float32 timestamps keep file
     order;
  3. group rows by user in that order and split each user's rows with _calcu_split_ids(tot,
     [0.8, 0.1, 0.1]) (validation and test are rounded down, then raised to one row when
     0 < ratio * tot < 1, as long as more than one training row remains).
Protocols:
  general     (BPR, NeuMF)        tot = the user's n interactions;
  sequential  (SASRec, BERT4Rec)  SequentialDataset.data_augmentation() first turns the user's
                                  n interactions into n - 1 rows (targets 2..n, each with its
                                  history), so tot = n - 1; the first interaction is history only
                                  and is counted as training data here (it is part of every
                                  training sequence); users with n = 1 are never used.

Verification: the reconstructed validation/test (user, item) pairs are compared with
  results/BPR_{dataset}_{protocol}/*/ground_truth(_val).csv      (general; RecBole keeps one row
                                                                  per distinct positive item)
  results/SASRec_{dataset}_{protocol}/*/ground_truth(_val).csv   (sequential; one row per target)
as sets (general) and multisets (sequential). The ground-truth files of the other model of each
family and of every configuration are checked to be byte-identical to these. Any mismatch is
reported in split_verification.csv and makes the script exit with status 1.

Output (ecir_paper/rq1_generality/output/training_split/):
  {dataset}_split.csv.gz        user_id, item_id, pos (0-based chronological position within the
                                user), n_user, split_general, split_seq
                                (train / valid / test / unused)
  {dataset}_item_counts.csv     item_id, n_all, n_train_general, n_train_seq
  {dataset}_user_counts.csv     user_id, n_all, n_{train,valid,test}_general, n_{train,valid,test}_seq
  split_verification.csv        dataset, protocol, split, n_reconstructed, n_stored, match
  split_summary.csv             per dataset: users, items, interactions, evaluated users and rows
                                per protocol and split, max |train_general - train_seq| per user

Usage:
    python3 15_build_training_split.py
    python3 15_build_training_split.py --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]                  # repository root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global OUT_DIR
    OUT_DIR = cfg.out_dir("rq1") / "training_split"


_bind_paths(cfgmod.load())

RATIOS = [0.8, 0.1, 0.1]
GENERAL_MODELS = ["BPR", "NeuMF"]
SEQUENTIAL_MODELS = ["SASRec", "BERT4Rec"]


def calcu_split_counts(tot: int, ratios=RATIOS) -> tuple:
    """Exact copy of RecBole's Dataset._calcu_split_ids, returning the part sizes."""
    cnt = [int(ratios[i] * tot) for i in range(len(ratios))]
    cnt[0] = tot - sum(cnt[1:])
    for i in range(1, len(ratios)):
        if cnt[0] <= 1:
            break
        if 0 < ratios[-i] * tot < 1:
            cnt[-i] += 1
            cnt[0] -= 1
    return tuple(cnt)


def _fields(dataset: str, protocol: str) -> tuple:
    import yaml
    conf = REPO_ROOT / "dataset_conf" / f"{dataset}_{protocol}.yaml"
    raw = yaml.safe_load(open(conf)) if conf.exists() else {}
    return (raw.get("USER_ID_FIELD", "user_id"), raw.get("ITEM_ID_FIELD", "item_id"),
            raw.get("TIME_FIELD", "timestamp"))


def _load_sorted(dataset_dir: Path, dataset: str, protocol: str):
    import numpy as np
    import pandas as pd
    ufield, ifield, tfield = _fields(dataset, protocol)
    inter = dataset_dir / dataset / f"{dataset}.inter"
    header = open(inter).readline().rstrip("\n").split("\t")
    col = {h.split(":")[0]: h for h in header}
    df = pd.read_csv(inter, sep="\t", usecols=[col[ufield], col[ifield], col[tfield]],
                     dtype={col[ufield]: str, col[ifield]: str, col[tfield]: np.float64})
    df = df[[col[ufield], col[ifield], col[tfield]]]
    df.columns = ["user_id", "item_id", "timestamp"]
    ts32 = df["timestamp"].to_numpy().astype(np.float32)          # torch.FloatTensor(value)
    order = np.argsort(ts32, kind="stable")                       # Interaction.sort
    df = df.iloc[order].reset_index(drop=True)
    df = df.drop(columns="timestamp")
    df["pos"] = df.groupby("user_id", sort=False).cumcount().astype(np.int64)
    df["n_user"] = df.groupby("user_id", sort=False)["pos"].transform("size").astype(np.int64)
    return df


def _assign_splits(df):
    import numpy as np
    n = df["n_user"].to_numpy()
    pos = df["pos"].to_numpy()
    uniq = np.unique(n)
    # general: tot = n
    tr_g = np.zeros(n.max() + 1, dtype=np.int64)
    va_g = np.zeros(n.max() + 1, dtype=np.int64)
    tr_s = np.zeros(n.max() + 1, dtype=np.int64)
    va_s = np.zeros(n.max() + 1, dtype=np.int64)
    for t in uniq:
        a, b, _ = calcu_split_counts(int(t))
        tr_g[t], va_g[t] = a, b
        if t >= 2:
            a, b, _ = calcu_split_counts(int(t) - 1)
            tr_s[t], va_s[t] = a, b
    gen = np.where(pos < tr_g[n], "train", np.where(pos < tr_g[n] + va_g[n], "valid", "test"))
    # sequential: row index r = pos - 1 over n - 1 rows; pos 0 is history (training data)
    r = pos - 1
    seq = np.where(n < 2, "unused",
                   np.where(pos == 0, "train",
                            np.where(r < tr_s[n], "train",
                                     np.where(r < tr_s[n] + va_s[n], "valid", "test"))))
    df["split_general"] = gen
    df["split_seq"] = seq
    return df


def _first_config_dir(results_dir: Path, group: str) -> Path | None:
    gdir = results_dir / group
    if not gdir.is_dir():
        return None
    cands = sorted(d for d in gdir.iterdir() if d.is_dir() and (d / "ground_truth.csv").exists())
    return cands[0] if cands else None


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(df, results_dir: Path, dataset: str, protocol: str) -> list:
    import pandas as pd
    from collections import Counter
    rows = []
    for family, models, col, as_multiset in (("general", GENERAL_MODELS, "split_general", False),
                                             ("sequential", SEQUENTIAL_MODELS, "split_seq", True)):
        ref_dir = _first_config_dir(results_dir, cfgmod.group_name(models[0], dataset, protocol))
        if ref_dir is None:
            continue
        for split, fname in (("valid", "ground_truth_val.csv"), ("test", "ground_truth.csv")):
            stored = pd.read_csv(ref_dir / fname, dtype=str, usecols=["user_id", "item_id"])
            rec = df.loc[df[col] == split, ["user_id", "item_id"]]
            if as_multiset:
                a = Counter(zip(rec["user_id"], rec["item_id"]))
                b = Counter(zip(stored["user_id"], stored["item_id"]))
                n_rec, n_sto = sum(a.values()), sum(b.values())
            else:
                a = set(zip(rec["user_id"], rec["item_id"]))
                b = set(zip(stored["user_id"], stored["item_id"]))
                n_rec, n_sto = len(a), len(stored)
            rows.append({"dataset": dataset, "protocol": family, "split": split,
                         "n_reconstructed": n_rec, "n_stored": n_sto,
                         "match": bool(a == b and n_rec == n_sto)})
            # every configuration of both models of the family stores the same file
            ref_hash = _md5(ref_dir / fname)
            same = True
            for m in models:
                gdir = results_dir / cfgmod.group_name(m, dataset, protocol)
                if not gdir.is_dir():
                    continue
                for cdir in sorted(d for d in gdir.iterdir() if d.is_dir()):
                    if (cdir / fname).exists() and _md5(cdir / fname) != ref_hash:
                        same = False
            rows.append({"dataset": dataset, "protocol": family, "split": f"{split}_identical_files",
                         "n_reconstructed": "", "n_stored": "", "match": same})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    protocol = cfg.coverage["protocol"]
    datasets = list(cfg.coverage["datasets"])
    outs = [OUT_DIR / f"{d}_split.csv.gz" for d in datasets] + [
        OUT_DIR / "split_verification.csv", OUT_DIR / "split_summary.csv"]
    if skip.already_done(*outs, force=args.force):
        print(f"15_build_training_split.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "yaml"], cfg)
    import numpy as np

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verification, summary = [], []
    for dataset in datasets:
        df = _assign_splits(_load_sorted(cfg.paths["dataset_dir"], dataset, protocol))
        verification += _verify(df, cfg.paths["results_dir"], dataset, protocol)

        df.to_csv(OUT_DIR / f"{dataset}_split.csv.gz", index=False, compression="gzip")
        items = df.groupby("item_id").agg(
            n_all=("pos", "size"),
            n_train_general=("split_general", lambda s: int((s == "train").sum())),
            n_train_seq=("split_seq", lambda s: int((s == "train").sum())))
        items.to_csv(OUT_DIR / f"{dataset}_item_counts.csv")
        users = df.groupby("user_id").agg(n_all=("pos", "size"))
        for col, tag in (("split_general", "general"), ("split_seq", "seq")):
            for split in ("train", "valid", "test"):
                users[f"n_{split}_{tag}"] = (df[col] == split).groupby(df["user_id"]).sum()
        users.to_csv(OUT_DIR / f"{dataset}_user_counts.csv")

        test_g = users[users["n_test_general"] > 0]
        test_s = users[users["n_test_seq"] > 0]
        summary.append({
            "dataset": dataset, "users": len(users), "items": int(df["item_id"].nunique()),
            "interactions": len(df),
            "mean_inter_per_user": len(df) / len(users),
            "mean_inter_per_item": len(df) / df["item_id"].nunique(),
            "users_n1": int((users["n_all"] == 1).sum()),
            "test_users_general": len(test_g),
            "valid_users_general": int((users["n_valid_general"] > 0).sum()),
            "test_rows_general": int(test_g["n_test_general"].sum()),
            "test_users_seq": len(test_s),
            "valid_users_seq": int((users["n_valid_seq"] > 0).sum()),
            "test_rows_seq": int(users["n_test_seq"].sum()),
            "valid_rows_seq": int(users["n_valid_seq"].sum()),
            "share_test_users_general_one_train": float((test_g["n_train_general"] == 1).mean()),
            "share_test_users_seq_one_train": float((test_s["n_train_seq"] == 1).mean()),
            "median_train_general_test_users": float(test_g["n_train_general"].median()),
            "test_users_general_train_ge5": int((test_g["n_train_general"] >= 5).sum()),
            "max_abs_train_general_minus_seq": int(
                (users.loc[users["n_all"] >= 2, "n_train_general"]
                 - users.loc[users["n_all"] >= 2, "n_train_seq"]).abs().max()),
        })
        print(summary[-1])
        del df

    for path, rows in ((OUT_DIR / "split_verification.csv", verification),
                       (OUT_DIR / "split_summary.csv", summary)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    bad = [r for r in verification if not r["match"]]
    for r in verification:
        print(r)
    if bad:
        print("VERIFICATION FAILED:", bad)
        return 1
    print("all reconstructed validation/test splits match the stored ground truth")
    _ = np
    return 0


if __name__ == "__main__":
    sys.exit(main())
