#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/14_build_group_regret.py — does the training seed cost some
user groups more than others? Regret per training-profile group (13_build_training_profile_
groups.py) for the eight model-dataset pairs where the groups are defined (ML-1M, Steam users with
>= 5 training interactions), with the seed's contribution isolated as a difference in differences.

Selection is unchanged from RQ1: the configuration chosen with seed s is the validation winner on
all users (ecir_paper/rq1_generality/output/seed_means/regret_matrix.csv). Test NDCG@10 per user comes
from results/{group}/{config}/metrics_{config}_seed_{N}.csv; for SASRec/BERT4Rec (one row per test
prediction) the rows of a user are averaged first, so every user counts once in a group mean.

For group g, m_g(c, t) = mean test NDCG@10 of g's users for configuration c trained with seed t,
O_g(t) = max_c m_g(c, t) (attainable NDCG@10), ch(s) = configuration selected with seed s:
  same_abs(t)   O_g(t) - m_g(ch(t), t)
  cross_abs(t)  mean_{s != t} [O_g(t) - m_g(ch(s), t)]
  delta_abs(t)  cross_abs(t) - same_abs(t) = m_g(ch(t), t) - mean_{s != t} m_g(ch(s), t), the NDCG@10
                the group loses because the configuration was selected with another seed; the group
                oracle cancels, so this estimand has no winner's-curse bias
  *_rel         the same divided by O_g(t), in % (secondary)
Pair-level values are means over the ten evaluation seeds. hits_min is the smallest number of
group users with a hit in the top 10 over all (configuration, seed) cells; cells with fewer than 30
are flagged.

Contrast Niche - Blockbuster-focused of delta (absolute and relative), per pair:
  perm_p   two-sided user-label permutation test (10,000 relabelings of the pooled Niche and
           Blockbuster-focused users with the group sizes fixed; the whole statistic, oracle
           included, is recomputed for every relabeling; p = (count + 1) / (B + 1));
  ci       95% user-bootstrap interval (2,000 resamples within each group).
Across the eight pairs: exact two-sided sign tests, and Holm's correction of the permutation
p-values over the eight pairs of each measure (columns *_perm_p_holm; counts of pairs with Holm
p < 0.05 by direction in the tests file). The same counts are given for the regret
levels (cross-seed relative and absolute regret) that the earlier version of the paper compared.
Groupings: tie_seed 0 (primary) and tie_seed 1 (sensitivity).

Output (ecir_paper/rq3_distribution/output/group_regret/):
  group_regret_per_pair.csv    grouping, model, dataset, group, users, predictions, attainable,
                               same/cross/delta abs and rel, hits_min, low_hits, seed-bootstrap CI
                               of delta_abs
  group_contrast_per_pair.csv  grouping, model, dataset, contrast values, CIs, permutation p
  group_contrast_tests.csv     sign tests across pairs per grouping and measure
  group_regret_per_dataset.csv means over the four models per dataset and group

Usage:
    python3 14_build_group_regret.py [--perm 10000] [--boot 2000] [--seed 2027] [--force]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import divergence_stats as dstats                    # noqa: E402
from common import parallel                                      # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global GROUPS_DIR, REGRET, OUT_DIR
    GROUPS_DIR = cfg.out_dir("rq3") / "train_groups"
    REGRET = cfg.out_dir("rq1") / "seed_means" / "regret_matrix.csv"
    OUT_DIR = cfg.out_dir("rq3") / "group_regret"


_bind_paths(cfgmod.load())

DATASETS = ["ml-1m", "steam-merged"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
SEGMENTS = ["niche", "diverse", "blockbuster_focused"]
GROUPINGS = {"tie_seed0": "group", "tie_seed1": "group_seed1"}
MIN_HITS = 30


def _load_matrix(payload: tuple) -> dict:
    """X[u, c, t] test NDCG@10 and hit indicator for the users in scope."""
    import numpy as np
    import pandas as pd
    gdir, users, metric = payload
    configs = sorted(d.name for d in gdir.iterdir() if d.is_dir())
    seeds = list(range(1, 11))
    idx = pd.Index(users)
    X = np.full((len(users), len(configs), len(seeds)), np.nan)
    H = np.zeros((len(users), len(configs), len(seeds)), dtype=bool)
    for ci, c in enumerate(configs):
        for ti, t in enumerate(seeds):
            df = pd.read_csv(gdir / c / f"metrics_{c}_seed_{t}.csv", usecols=["user_id", metric],
                             dtype={"user_id": str})
            df = df[df["user_id"].isin(idx)]
            per_user = df.groupby("user_id")[metric].mean()
            X[:, ci, ti] = per_user.reindex(idx).to_numpy()
            H[:, ci, ti] = (df.groupby("user_id")[metric].max().reindex(idx) > 0).to_numpy()
    return {"group": gdir.name, "configs": configs, "X": X, "H": H}


def _stats(M, ch):
    """M: (..., C, T) group means; ch: (T,) selected configuration index per seed.
    Returns dict of (..., T) arrays."""
    import numpy as np
    T = M.shape[-1]
    O = M.max(axis=-2)                                           # (..., T)
    sel = M[..., ch, :]                                          # (..., S, T): m(ch(s), t)
    diag = np.stack([sel[..., t, t] for t in range(T)], axis=-1)
    off = (sel.sum(axis=-2) - diag) / (T - 1)
    same_abs = O - diag
    cross_abs = O - off
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = lambda x: np.where(O > 0, 100.0 * x / O, np.nan)   # noqa: E731
        return {"O": O, "same_abs": same_abs, "cross_abs": cross_abs,
                "delta_abs": cross_abs - same_abs, "same_rel": rel(same_abs),
                "cross_rel": rel(cross_abs), "delta_rel": rel(cross_abs - same_abs)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / n for n in ("group_regret_per_pair.csv", "group_contrast_per_pair.csv",
                                  "group_contrast_tests.csv", "group_regret_per_dataset.csv")]
    if skip.already_done(*outs, force=args.force):
        print(f"14_build_group_regret.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    import pandas as pd
    from scipy import stats

    protocol = cfg.coverage["protocol"]
    metric = cfg.metrics.get("primary", "ndcg@10")
    regret = pd.read_csv(REGRET)
    groups = {d: pd.read_csv(GROUPS_DIR / f"{d}_train_groups.csv", dtype={"user_id": str})
              for d in DATASETS}
    pairs = [(m, d) for d in DATASETS for m in MODEL_ORDER]
    payloads = [(cfg.paths["results_dir"] / cfgmod.group_name(m, d, protocol),
                 groups[d]["user_id"].tolist(), metric) for (m, d) in pairs]
    mats = parallel.run_parallel(_load_matrix, payloads, cfg, use_processes=True,
                                 desc="14_build_group_regret.py: metrics scan")
    rng = np.random.default_rng(args.seed)

    per_pair, contrasts = [], []
    for (model, dataset), mat in zip(pairs, mats):
        X, H, configs = mat["X"], mat["H"], mat["configs"]
        assert not np.isnan(X).any(), (model, dataset)
        g = regret[regret["group"] == mat["group"]]
        chosen = g[g["sel_seed"] == g["eval_seed"]].set_index("sel_seed")["chosen_config"]
        ch = np.array([configs.index(chosen[s]) for s in range(1, 11)])
        gdf = groups[dataset]
        n_pred = gdf["n_test_pred_seq"].to_numpy()
        for gname, col in GROUPINGS.items():
            labels = gdf[col].to_numpy()
            for seg in SEGMENTS + ["all"]:
                mask = np.ones(len(labels), bool) if seg == "all" else labels == seg
                st = _stats(X[mask].mean(axis=0), ch)
                hits = H[mask].sum(axis=0)
                boot = []
                R = st["O"][None, :] - X[mask].mean(axis=0)[ch]         # (S, T) abs regret
                for _ in range(args.boot if gname == "tie_seed0" else 0):
                    idx = rng.integers(0, 10, size=10)
                    same = np.mean(R[idx, idx])
                    cr = np.mean([np.mean(R[idx[[i for i in range(10) if idx[i] != idx[j]]],
                                            idx[j]]) for j in range(10)
                                  if any(idx[i] != idx[j] for i in range(10))])
                    boot.append(cr - same)
                row = {"grouping": gname, "model": model, "dataset": dataset, "group": seg,
                       "users": int(mask.sum()),
                       "predictions": int(n_pred[mask].sum()) if model in ("SASRec", "BERT4Rec")
                       else int(mask.sum()),
                       "attainable": float(st["O"].mean()),
                       **{k: float(np.mean(st[k])) for k in ("same_abs", "cross_abs", "delta_abs",
                                                             "same_rel", "cross_rel", "delta_rel")},
                       "hits_min": int(hits.min()), "hits_median": float(np.median(hits)),
                       "low_hits": bool(hits.min() < MIN_HITS),
                       "delta_abs_seedboot_lo": float(np.percentile(boot, 2.5)) if boot else "",
                       "delta_abs_seedboot_hi": float(np.percentile(boot, 97.5)) if boot else ""}
                per_pair.append(row)

            # Niche - Blockbuster contrast with user-label permutations and user bootstrap
            nb = np.where((labels == "niche") | (labels == "blockbuster_focused"))[0]
            is_n = labels[nb] == "niche"
            Xnb = X[nb].reshape(len(nb), -1)
            C, T = X.shape[1], X.shape[2]

            def contrast(wn, wb):
                Mn = (wn @ Xnb).reshape(-1, C, T)
                Mb = (wb @ Xnb).reshape(-1, C, T)
                a, b = _stats(Mn, ch), _stats(Mb, ch)
                return {k: (a[k] - b[k]).mean(axis=-1) for k in
                        ("delta_abs", "delta_rel", "cross_rel", "cross_abs", "same_rel", "same_abs")}

            nN, nB = int(is_n.sum()), int((~is_n).sum())
            obs = contrast((is_n / nN)[None, :], ((~is_n) / nB)[None, :])
            perm = {k: [] for k in obs}
            for start in range(0, args.perm, 1000):
                bsz = min(1000, args.perm - start)
                L = np.zeros((bsz, len(nb)))
                for b in range(bsz):
                    L[b, rng.permutation(len(nb))[:nN]] = 1.0
                res = contrast(L / nN, (1 - L) / nB)
                for k in perm:
                    perm[k].append(res[k])
            perm = {k: np.concatenate(v) for k, v in perm.items()}
            Wn = np.zeros((args.boot, len(nb)))
            Wb = np.zeros((args.boot, len(nb)))
            pos_n, pos_b = np.where(is_n)[0], np.where(~is_n)[0]
            for b in range(args.boot):
                Wn[b] = np.bincount(rng.choice(pos_n, nN), minlength=len(nb)) / nN
                Wb[b] = np.bincount(rng.choice(pos_b, nB), minlength=len(nb)) / nB
            bres = contrast(Wn, Wb)
            row = {"grouping": gname, "model": model, "dataset": dataset,
                   "n_niche": nN, "n_block": nB}
            for k in obs:
                o = float(obs[k][0])
                row[f"{k}_diff"] = o
                row[f"{k}_perm_p"] = float(((np.abs(perm[k]) >= abs(o) - 1e-15).sum() + 1)
                                           / (len(perm[k]) + 1))
                row[f"{k}_ci_lo"] = float(np.percentile(bres[k], 2.5))
                row[f"{k}_ci_hi"] = float(np.percentile(bres[k], 97.5))
            contrasts.append(row)
            print(f"{gname} {model:8s} {dataset:13s} dN-dB abs {row['delta_abs_diff']:+.6f} "
                  f"(p {row['delta_abs_perm_p']:.3f}) rel {row['delta_rel_diff']:+.3f} "
                  f"(p {row['delta_rel_perm_p']:.3f}) | crossrel N-B {row['cross_rel_diff']:+.3f}")

    pp = pd.DataFrame(per_pair)
    cc = pd.DataFrame(contrasts)
    measures = ("delta_abs", "delta_rel", "cross_rel", "cross_abs", "same_rel", "same_abs")
    for gname in GROUPINGS:
        m = cc["grouping"] == gname
        for k in measures:
            cc.loc[m, f"{k}_perm_p_holm"] = dstats.holm(cc.loc[m, f"{k}_perm_p"].tolist())
    tests = []
    for gname in GROUPINGS:
        sub = cc[cc["grouping"] == gname]
        for scope, s2 in (("all", sub), ("ml-1m", sub[sub["dataset"] == "ml-1m"]),
                          ("steam-merged", sub[sub["dataset"] == "steam-merged"])):
            for k in ("delta_abs", "delta_rel", "cross_rel", "cross_abs", "same_rel"):
                d = s2[f"{k}_diff"]
                pos, neg = int((d > 1e-15).sum()), int((d < -1e-15).sum())
                sig = s2[f"{k}_perm_p"] < 0.05
                sig_h = s2[f"{k}_perm_p_holm"] < 0.05
                tests.append({"grouping": gname, "scope": scope, "measure": f"{k} niche-block",
                              "n_pos": pos, "n_neg": neg,
                              "sign_p_two_sided": stats.binomtest(pos, pos + neg, 0.5).pvalue
                              if pos + neg else float("nan"),
                              "median_diff": float(d.median()),
                              "n_perm_p_lt_0.05": int(sig.sum()),
                              "n_perm_p_lt_0.05_pos": int((sig & (d > 0)).sum()),
                              "n_perm_p_lt_0.05_neg": int((sig & (d < 0)).sum()),
                              "n_holm_lt_0.05": int(sig_h.sum()),
                              "n_holm_lt_0.05_pos": int((sig_h & (d > 0)).sum()),
                              "n_holm_lt_0.05_neg": int((sig_h & (d < 0)).sum())})
    agg = (pp.groupby(["grouping", "dataset", "group"])
           [["users", "attainable", "same_abs", "cross_abs", "delta_abs", "same_rel", "cross_rel",
             "delta_rel"]].mean().reset_index())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pp.to_csv(OUT_DIR / "group_regret_per_pair.csv", index=False)
    cc.to_csv(OUT_DIR / "group_contrast_per_pair.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT_DIR / "group_contrast_tests.csv", index=False)
    agg.to_csv(OUT_DIR / "group_regret_per_dataset.csv", index=False)
    print(pd.DataFrame(tests).to_string())
    print(agg[agg["grouping"] == "tie_seed0"].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
