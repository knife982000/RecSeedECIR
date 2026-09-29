#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/14_build_list_pass.py — one pass over every stored top-10 list
(results/{group}/{config}/recs_{config}_seed_{N}.csv, test split) that computes the list-level
quantities used by RQ2 and RQ3, with item popularity and profile size counted on the TRAINING
split (ecir_paper/rq1_generality/output/training_split/, reconstructed and verified by
ecir_paper/rq1_generality/scripts/15_build_training_split.py).

List convention: the recs files of SASRec/BERT4Rec hold one row per test prediction; like
sim_analysis.py and ecir_paper/common/divergence_io.py, only the LAST row of each user is kept,
so every user has one list per seed (row order is identical across seeds). Only users present in
all seeds' files are used. Items are factorised to integer codes per configuration.

Per (group, configuration), with X[u, s, p] = item at position p of user u's list under seed s:
  Jaccard@10     per user, mean over the 45 seed pairs of |A n B| / |A u B|
  overlap@i      prefix overlap |A@i n B@i| / i for depth i = 1..10, mean over users and seed
                 pairs (positional agreement; overlap@10 = |A n B| / 10 is set agreement on the
                 same scale), and AO@10 = mean_i overlap@i
  recurrence     for every occurrence (u, s, p): c = number of seeds whose list for u contains
                 the item (lists hold distinct items, so c counts occurrences). Per position p:
                 share_persistent = P(c >= 2) (the paper's earlier persistence criterion) and
                 pairwise = E[(c - 1) / 9], the probability that the item recurs in the list of
                 one other, randomly chosen seed
  within-user popularity (Hyp. 2, within-user form): per user, mean lc = log10(1 + n_i) over
                 the DISTINCT items with c >= 2 (persistent) and with c = 1 (seed-unique), n_i =
                 training interactions of item i in the protocol's training split
  rec_lc         per user, mean lc of all recommended occurrences (10 seeds x 10 positions)
  collapse       per seed: share of users whose list equals the most common list, and the number
                 of distinct items over all lists; summarised by the median over seeds

Output (ecir_paper/rq2_mechanism/output/list_pass/):
  list_pass_per_config.csv         group, model, dataset, config, n_users, mean Jaccard@10,
                                   overlap@1..@10, AO@10, collapse statistics
  position_recurrence.csv          group, model, dataset, config, position, n, share_persistent,
                                   pairwise_recurrence
  per_user/{group}.csv.gz          user_id, n_train (protocol's training split), jaccard (mean over
                                   configurations), rec_lc, hyp2_diff (mean over configurations of
                                   persistent minus seed-unique mean lc; NaN if never defined),
                                   hyp2_n_configs

Usage:
    python3 14_build_list_pass.py
    python3 14_build_list_pass.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import parallel                                      # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global SPLIT_DIR, OUT_DIR
    SPLIT_DIR = cfg.out_dir("rq1") / "training_split"
    OUT_DIR = cfg.out_dir("rq2") / "list_pass"


_bind_paths(cfgmod.load())

SEQUENTIAL = {"SASRec", "BERT4Rec"}
K = 10


def _seed_files(cdir: Path, config: str) -> dict:
    out = {}
    for f in sorted(cdir.glob(f"recs_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def _config_pass(payload: tuple) -> dict:
    import numpy as np
    import pandas as pd

    gdir, model, dataset, config, lc_path = payload
    files = _seed_files(gdir / config, config)
    frames = {}
    for s, f in files.items():
        df = pd.read_csv(f, dtype=str).drop_duplicates("user_id", keep="last").set_index("user_id")
        frames[s] = df.iloc[:, :K]
    seeds = sorted(frames)
    common = frames[seeds[0]].index
    for s in seeds[1:]:
        common = common.intersection(frames[s].index)
    common = common.sort_values()
    raw = np.stack([frames[s].loc[common].to_numpy() for s in seeds], axis=1)     # (U, S, K)
    codes, uniques = pd.factorize(pd.Series(raw.ravel()), use_na_sentinel=True)
    X = codes.reshape(raw.shape).astype(np.int64)
    lc_map = pd.read_csv(lc_path, dtype={"item_id": str}).set_index("item_id")["lc"]
    lc_codes = np.array([float(lc_map.get(i, 0.0)) for i in uniques])
    del raw, frames
    U, S, KK = X.shape
    valid = X >= 0

    # pairwise agreement
    jac = np.zeros(U)
    overlap = np.zeros(KK)
    npairs = 0
    for a, b in itertools.combinations(range(S), 2):
        eq = (X[:, a, :, None] == X[:, b, None, :]) & valid[:, a, :, None]
        inter = eq.sum(axis=(1, 2))
        la, lb = valid[:, a].sum(axis=1), valid[:, b].sum(axis=1)
        union = la + lb - inter
        jac += np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        cum = eq.cumsum(axis=1).cumsum(axis=2)                    # prefix counts
        for i in range(KK):
            overlap[i] += (cum[:, i, i] / (i + 1)).mean()
        npairs += 1
    jac /= npairs
    overlap /= npairs

    # recurrence counts c[u, s, p]
    c = np.zeros((U, S, KK), dtype=np.int64)
    for s in range(S):
        for s2 in range(S):
            c[:, s, :] += (X[:, s, :, None] == X[:, s2, None, :]).any(axis=2)
    c = np.where(valid, c, 0)
    share_persist = [(c[:, :, p][valid[:, :, p]] >= 2).mean() for p in range(KK)]
    pairwise = [((c[:, :, p][valid[:, :, p]] - 1) / (S - 1)).mean() for p in range(KK)]
    npos = [int(valid[:, :, p].sum()) for p in range(KK)]

    lc = np.where(valid, lc_codes[np.where(valid, X, 0)], 0.0)
    w = np.where(valid, 1.0 / np.maximum(c, 1), 0.0)              # distinct-item weights
    pers = valid & (c >= 2)
    uniq = valid & (c == 1)
    n_p = (w * pers).sum(axis=(1, 2))
    n_q = (w * uniq).sum(axis=(1, 2))
    mean_p = np.where(n_p > 0, (w * lc * pers).sum(axis=(1, 2)) / np.maximum(n_p, 1e-12), np.nan)
    mean_q = np.where(n_q > 0, (w * lc * uniq).sum(axis=(1, 2)) / np.maximum(n_q, 1e-12), np.nan)
    rec_lc = lc.sum(axis=(1, 2)) / np.maximum(valid.sum(axis=(1, 2)), 1)

    # collapse: most common list per seed
    top_share, n_items = [], []
    for s in range(S):
        rows = pd.Series([tuple(r) for r in X[:, s, :]])
        top_share.append(rows.value_counts().iloc[0] / U)
        n_items.append(len(np.unique(X[:, s, :][valid[:, s, :]])))

    return {
        "config": config, "users": np.asarray(common), "jac": jac, "rec_lc": rec_lc,
        "hyp2": mean_p - mean_q,
        "summary": {"group": gdir.name, "model": model, "dataset": dataset, "config": config,
                    "n_users": U, "jaccard10": float(jac.mean()),
                    **{f"overlap{i + 1}": float(overlap[i]) for i in range(KK)},
                    "ao10": float(overlap.mean()),
                    "top_list_share_median": float(np.median(top_share)),
                    "top_list_share_max": float(np.max(top_share)),
                    "distinct_items_median": float(np.median(n_items))},
        "positions": [{"group": gdir.name, "model": model, "dataset": dataset, "config": config,
                       "position": p + 1, "n": npos[p], "share_persistent": float(share_persist[p]),
                       "pairwise_recurrence": float(pairwise[p])} for p in range(KK)],
    }


def _write_lc(dataset: str, tag: str, out: Path) -> Path:
    import numpy as np
    import pandas as pd
    items = pd.read_csv(SPLIT_DIR / f"{dataset}_item_counts.csv", dtype={"item_id": str})
    col = "n_train_seq" if tag == "seq" else "n_train_general"
    path = out / f"lc_{dataset}_{tag}.csv"
    pd.DataFrame({"item_id": items["item_id"], "lc": np.log10(1 + items[col])}).to_csv(path,
                                                                                    index=False)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    groups = cfgmod.discover_groups(cfg)
    outs = [OUT_DIR / "list_pass_per_config.csv", OUT_DIR / "position_recurrence.csv"] + [
        OUT_DIR / "per_user" / f"{cfgmod.group_name(m, d, p)}.csv.gz" for (m, d, p) in groups]
    if skip.already_done(*outs, force=args.force):
        print(f"14_build_list_pass.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas"], cfg)
    import numpy as np
    import pandas as pd

    (OUT_DIR / "per_user").mkdir(parents=True, exist_ok=True)
    lc_paths = {}
    for (_m, d, _p) in groups:
        for tag in ("general", "seq"):
            if (d, tag) not in lc_paths:
                lc_paths[(d, tag)] = _write_lc(d, tag, OUT_DIR)
    payloads = []
    for (model, dataset, protocol) in groups:
        gdir = cfg.paths["results_dir"] / cfgmod.group_name(model, dataset, protocol)
        tag = "seq" if model in SEQUENTIAL else "general"
        configs = sorted(d.name for d in gdir.iterdir() if d.is_dir() and any(d.glob("recs_*.csv")))
        payloads += [(gdir, model, dataset, c, lc_paths[(dataset, tag)]) for c in configs]
    cfg.runtime["threads"] = min(cfg.runtime.get("threads") or 8, 8)
    results = parallel.run_parallel(_config_pass, payloads, cfg, use_processes=True,
                                    desc="14_build_list_pass.py: per-config list pass")

    summaries = [r["summary"] for r in results]
    positions = [p for r in results for p in r["positions"]]
    for path, rows in ((OUT_DIR / "list_pass_per_config.csv", summaries),
                       (OUT_DIR / "position_recurrence.csv", positions)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")

    for (model, dataset, protocol) in groups:
        group = cfgmod.group_name(model, dataset, protocol)
        res = [r for r, p in zip(results, payloads) if p[0].name == group]
        users = res[0]["users"]
        assert all(np.array_equal(r["users"], users) for r in res), group
        jac = np.mean([r["jac"] for r in res], axis=0)
        rec_lc = np.mean([r["rec_lc"] for r in res], axis=0)
        H = np.vstack([r["hyp2"] for r in res])
        n_ok = (~np.isnan(H)).sum(axis=0)
        with np.errstate(invalid="ignore"):
            hyp2 = np.where(n_ok > 0, np.nansum(H, axis=0) / np.maximum(n_ok, 1), np.nan)
        counts = pd.read_csv(SPLIT_DIR / f"{dataset}_user_counts.csv", dtype={"user_id": str}
                             ).set_index("user_id")
        col = "n_train_seq" if model in SEQUENTIAL else "n_train_general"
        out = pd.DataFrame({"user_id": users, "n_train": counts[col].reindex(users).to_numpy(),
                            "jaccard": jac, "rec_lc": rec_lc, "hyp2_diff": hyp2,
                            "hyp2_n_configs": n_ok})
        out.to_csv(OUT_DIR / "per_user" / f"{group}.csv.gz", index=False, compression="gzip")
        print(f"{group}: users {len(out)}, mean Jaccard@10 {jac.mean():.4f}, "
              f"hyp2 defined for {int((n_ok > 0).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
