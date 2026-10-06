#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/24_build_degeneracy.py — are some model-dataset pairs (BPR on
Amazon in particular) degenerate, and on how many hits do the relative regrets of small user
groups (Niche on Amazon) rest?

For every pair, with the per-seed validation-selected configuration c*(s, V) (from
11_build_config_seed_means.py) and its stored test lists / per-unit metrics under seed s (results/),
averaged over the ten seeds:

  units_with_hit   evaluation units (users or test predictions) with hit@10 > 0, and the same per
                   user group (users mapped with user_groups/{dataset}_{protocol}.json, the groups
                   of the RQ3 segment scripts; a user counts once if any of their rows has a hit)
  coverage         distinct items in all top-10 lists / items in the dataset
  pop_share        share of recommendation slots filled by the 10 most popular TRAINING items of
                   the pair's protocol (15_build_training_split.py's item counts:
                   n_train_general for BPR/NeuMF, n_train_seq for SASRec/BERT4Rec)
  personalisation  1 - mean Jaccard@10 between the lists of two random units (2,000 pairs)
  seed_jaccard     mean Jaccard@10 between the lists of the same unit under two seeds, over the
                   45 seed pairs, for the most frequent validation winner

A near-random model has coverage near 1, tiny pop_share, personalisation near 1 and seed_jaccard
near 0; a popularity-like model has tiny coverage, large pop_share and small personalisation. The
hit counts show the precision behind group-level relative regret: a ~100% regret that rests on a
handful of hits is noise.

Output (ecir_paper/rq1_generality/output/degeneracy/):
  degeneracy.csv         one row per pair
  hits_per_group.csv     pair x user group: users, users with a hit (mean and min over seeds)
  degeneracy.tex         LaTeX tabular

Usage:
    python3 24_build_degeneracy.py
    python3 24_build_degeneracy.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402
from common.dataset_stats import DATASET_LABELS                  # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global MEANS_PATH, SPLIT_DIR, OUT_DIR
    MEANS_PATH = cfg.out_dir("rq1") / "seed_means" / "config_seed_means.csv"
    SPLIT_DIR = cfg.out_dir("rq1") / "training_split"
    OUT_DIR = cfg.out_dir("rq1") / "degeneracy"


_bind_paths(cfgmod.load())

SEQUENTIAL = {"SASRec", "BERT4Rec"}
N_UNIT_PAIRS = 2000
RNG_SEED = 2027


def _mean_jaccard(a, b) -> float:
    import numpy as np
    inter = np.array([len(set(x) & set(y)) for x, y in zip(a, b)])
    return float(np.mean(inter / (2 * a.shape[1] - inter)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    paths = [OUT_DIR / n for n in ("degeneracy.csv", "hits_per_group.csv", "degeneracy.tex")]
    if skip.already_done(*paths, force=args.force):
        print(f"24_build_degeneracy.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas"], cfg)
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(RNG_SEED)
    means = defaultdict(lambda: defaultdict(dict))
    with open(MEANS_PATH) as f:
        for r in csv.DictReader(f):
            means[r["group"]][r["config"]][int(r["seed"])] = float(r["val"])

    rows, grows, ds_cache = [], [], {}
    for (model, dataset, protocol) in cfgmod.discover_groups(cfg):
        group = cfgmod.group_name(model, dataset, protocol)
        cs = means.get(group)
        if not cs:
            continue
        if dataset not in ds_cache:
            ic = pd.read_csv(SPLIT_DIR / f"{dataset}_item_counts.csv", dtype={"item_id": str})
            ug = json.load(open(cfg.user_groups_dir / f"{dataset}_{protocol}.json"))
            ds_cache[dataset] = (
                len(ic),
                {"general": set(ic.nlargest(10, "n_train_general")["item_id"]),
                 "seq": set(ic.nlargest(10, "n_train_seq")["item_id"])},
                {u: v["group"] for u, v in ug["users"].items()},
            )
        n_items, top10, u2g = ds_cache[dataset]
        top = list(top10["seq" if model in SEQUENTIAL else "general"])

        configs = sorted(cs)
        seeds = sorted(set.intersection(*(set(cs[c]) for c in configs)))
        win = {s: max(configs, key=lambda c: (cs[c][s], c)) for s in seeds}
        gdir = cfg.results_dir / group
        hits, cov, pshare, pers = [], [], [], []
        ghits, gusers = defaultdict(list), {}
        n_units = 0
        for s in seeds:
            c = win[s]
            met = pd.read_csv(gdir / c / f"metrics_{c}_seed_{s}.csv",
                              usecols=["user_id", "hit@10"], dtype={"user_id": str})
            n_units = len(met)
            hits.append(int((met["hit@10"] > 0).sum()))
            per_user = met.groupby("user_id")["hit@10"].max()
            for g, sub in per_user.groupby(per_user.index.map(lambda u: u2g.get(u, "unassigned"))):
                ghits[g].append(int((sub > 0).sum()))
                gusers[g] = len(sub)
            items = pd.read_csv(gdir / c / f"recs_{c}_seed_{s}.csv", dtype=str).iloc[:, 1:].to_numpy()
            cov.append(len(np.unique(items)) / n_items)
            pshare.append(float(np.isin(items, top).mean()))
            idx = rng.integers(0, len(items), (N_UNIT_PAIRS, 2))
            idx = idx[idx[:, 0] != idx[:, 1]]
            pers.append(1.0 - _mean_jaccard(items[idx[:, 0]], items[idx[:, 1]]))

        mode_c = Counter(win.values()).most_common(1)[0][0]
        lists = {s: pd.read_csv(gdir / mode_c / f"recs_{mode_c}_seed_{s}.csv", dtype=str)
                    .iloc[:, 1:].to_numpy() for s in seeds}
        sj = [_mean_jaccard(lists[a], lists[b]) for a, b in itertools.combinations(seeds, 2)]

        rows.append({"model": model, "dataset": dataset, "n_units": n_units,
                     "units_with_hit": float(np.mean(hits)), "min_units_with_hit": min(hits),
                     "coverage": float(np.mean(cov)), "pop_share": float(np.mean(pshare)),
                     "personalisation": float(np.mean(pers)), "seed_jaccard": float(np.mean(sj)),
                     "mode_config": mode_c})
        for g in sorted(ghits):
            grows.append({"model": model, "dataset": dataset, "group": g, "users": gusers[g],
                          "users_with_hit_mean": float(np.mean(ghits[g])),
                          "users_with_hit_min": min(ghits[g])})
        print(f"{dataset} {model}: hits {np.mean(hits):.0f}/{n_units}  coverage {np.mean(cov):.3f}  "
              f"pop_share {np.mean(pshare):.3f}  personalisation {np.mean(pers):.3f}  "
              f"seed_jaccard {np.mean(sj):.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rs in zip(paths[:2], (rows, grows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)

    gh = {(r["model"], r["dataset"], r["group"]): r for r in grows}
    lines = ["% auto-generated by ecir_paper/rq1_generality/scripts/24_build_degeneracy.py",
             "\\begin{tabular}{llrrcccc}", "\\toprule",
             "Dataset & Model & Units w/ hit & Niche w/ hit & Coverage & Top-10 pop.\\ share & "
             "Personalis. & Seed Jaccard \\\\", "\\midrule"]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        first = True
        for r in [r for r in rows if r["dataset"] == ds]:
            n = gh.get((r["model"], ds, cfg.segments.get("niche", "Niche")))
            ntxt = f"{n['users_with_hit_mean']:.0f}/{n['users']:,}" if n else "--"
            lines.append(f"{DATASET_LABELS.get(ds, ds) if first else ''} & {r['model']} & "
                         f"{r['units_with_hit']:.0f}/{r['n_units']:,} & {ntxt} & "
                         f"{r['coverage']:.3f} & {r['pop_share']:.3f} & {r['personalisation']:.3f} & "
                         f"{r['seed_jaccard']:.3f} \\\\")
            first = False
        lines.append("\\addlinespace[2pt]")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    paths[2].write_text("\n".join(lines) + "\n")
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
