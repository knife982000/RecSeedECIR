#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/19_build_matched_population.py — RQ1 when validation and test
describe the same users.

Without an activity filter the per-user split gives a test item to every user with >= 2
interactions but a validation item only to users with >= 3 (sequential protocol: >= 3 and >= 4),
so on Steam and Amazon the configuration is selected on a smaller, more active population than
the one it is tested on (Table 1). This script repeats the RQ1 computations with the test
NDCG@10 of every (configuration, seed) averaged only over the users that also appear in the
validation file (for the sequential models: the test predictions of those users). Validation
scores, the selection rule and the regret definitions are unchanged: the per-group rows are
computed with 13_build_multiseed_selection.py's own _group_rows(), so same_seed, m1 (cross-seed),
m9 and test_floor mean exactly what they mean there. On ML-1M every test user has validation
data, so its values equal the unrestricted ones.

Reads results/{group}/{config}/metrics_{config}_seed_{N}.csv and metrics_val_*.csv (per-user or
per-prediction NDCG@10 at full precision) and, for comparison, 13's multiseed_summary.csv.

Output (ecir_paper/rq1_generality/output/matched_population/):
  matched_per_eval_seed.csv   as 13's multiseed_per_eval_seed.csv, restricted test users
  matched_summary.csv         per group: restricted n_test_users/rows and same/m1/m9/test_floor,
                              next to the unrestricted values; per-dataset and pooled means

Usage:
    python3 19_build_matched_population.py
    python3 19_build_matched_population.py --force
"""

from __future__ import annotations

import argparse
import csv
import importlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import config as cfgmod                              # noqa: E402
from common import parallel                                      # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global RQ1_OUT, OUT_DIR
    RQ1_OUT = cfg.out_dir("rq1")
    OUT_DIR = RQ1_OUT / "matched_population"


_bind_paths(cfgmod.load())

def _group_means(payload: tuple) -> dict:
    import pandas as pd
    gdir, metric = payload
    configs = sorted(d.name for d in gdir.iterdir() if d.is_dir())
    val_users = None
    rows, n_users, n_rows = [], None, None
    for c in configs:
        for f in sorted((gdir / c).glob(f"metrics_{c}_seed_*.csv")):
            s = int(re.search(r"_seed_(\d+)\.csv$", f.name).group(1))
            v = pd.read_csv(gdir / c / f"metrics_val_{c}_seed_{s}.csv", usecols=["user_id", metric],
                            dtype={"user_id": str})
            if val_users is None:
                val_users = set(v["user_id"])
            t = pd.read_csv(f, usecols=["user_id", metric], dtype={"user_id": str})
            keep = t["user_id"].isin(val_users)
            n_users, n_rows = int(t.loc[keep, "user_id"].nunique()), int(keep.sum())
            rows.append({"config": c, "seed": s, "val": float(v[metric].mean()),
                         "test": float(t.loc[keep, metric].mean()),
                         "test_all": float(t[metric].mean())})
    return {"group": gdir.name, "rows": rows, "n_users": n_users, "n_rows": n_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    per_path = OUT_DIR / "matched_per_eval_seed.csv"
    sum_path = OUT_DIR / "matched_summary.csv"
    if skip.already_done(per_path, sum_path, force=args.force):
        print(f"19_build_matched_population.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    ms = importlib.import_module("13_build_multiseed_selection")

    metric = cfg.metrics.get("primary", "ndcg@10")
    groups = cfgmod.discover_groups(cfg)
    payloads = [(cfg.paths["results_dir"] / cfgmod.group_name(m, d, p), metric)
                for (m, d, p) in groups]
    results = parallel.run_parallel(_group_means, payloads, cfg, use_processes=True,
                                    desc="19_build_matched_population.py: metrics scan")
    ref = {r["group"]: r for r in csv.DictReader(open(RQ1_OUT / "multiseed_selection" /
                                                      "multiseed_summary.csv"))}
    per_rows, summary = [], []
    for (model, dataset, _p), res in zip(groups, results):
        rows = ms._group_rows(res["group"], model, dataset, res["rows"])
        per_rows += rows
        r0 = ref[res["group"]]
        summary.append({"group": res["group"], "model": model, "dataset": dataset,
                        "n_test_users_matched": res["n_users"], "n_test_rows_matched": res["n_rows"],
                        **{f"{k}_matched": float(np.mean([r[k] for r in rows]))
                           for k in ("same_seed", "m1", "m9", "test_floor")},
                        **{f"{k}_all": float(r0[k]) for k in ("same_seed", "m1", "m9", "test_floor")}})
    for dataset in list(dict.fromkeys(s["dataset"] for s in summary)) + ["ALL"]:
        sub = summary if dataset == "ALL" else [s for s in summary if s["dataset"] == dataset]
        summary.append({"group": f"MEAN_{dataset}", "model": "", "dataset": dataset,
                        "n_test_users_matched": "", "n_test_rows_matched": "",
                        **{k: float(np.mean([s[k] for s in sub])) for k in sub[0]
                           if k.endswith("_matched") and not k.startswith("n_")},
                        **{k: float(np.mean([s[k] for s in sub])) for k in sub[0]
                           if k.endswith("_all")}})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((per_path, per_rows), (sum_path, summary)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    for s in summary:
        print(f"{s['group']:42s} matched same {s['same_seed_matched']:6.2f} cross {s['m1_matched']:6.2f}"
              f" m9 {s['m9_matched']:6.2f} test-rule {s['test_floor_matched']:6.2f} | all: same "
              f"{s['same_seed_all']:6.2f} cross {s['m1_all']:6.2f} m9 {s['m9_all']:6.2f} "
              f"test-rule {s['test_floor_all']:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
