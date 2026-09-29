#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/13_build_multiseed_selection.py — does selecting on the mean
validation score of several training seeds reduce cross-seed regret?

For every group and every evaluation seed t, the configuration is selected on the mean
validation nDCG@10 over a set M of m seeds drawn from the OTHER nine seeds (all C(9, m)
subsets are enumerated), and scored on seed t's test split against seed t's own test oracle
(the same relative-regret definition as crossregret_test.py). m = 1 reproduces the cross-seed
(off-diagonal) regret of the paper; m = 9 is leave-one-seed-out selection. Two reference points
are reported for the same evaluation seeds:
  same_seed   selection and evaluation on the same seed (the diagonal of the regret matrix);
  test_floor  the configuration with the best MEAN TEST score over the other nine seeds,
              scored on seed t -- what an oracle that knows the other seeds' test results would
              pick, i.e. the part of the regret that no validation-based rule can remove.
A one-sided paired Wilcoxon test (pairs: group x evaluation seed, n = 120) compares m = 1 with
m = 9, pooled over groups exactly like the cross-seed test in crossregret_test.py.

Reads 11_build_config_seed_means.py's config_seed_means.csv (full-precision means).

Output (ecir_paper/rq1_generality/output/multiseed_selection/):
  multiseed_per_eval_seed.csv   group, model, dataset, eval_seed, same_seed, m1..m9, test_floor
  multiseed_summary.csv         one row per group + POOLED: mean of each column above
  multiseed_test.csv            pooled Wilcoxon m1 > m9: n, p, rank-biserial

Usage:
    python3 13_build_multiseed_selection.py
    python3 13_build_multiseed_selection.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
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
    global IN_PATH, OUT_DIR
    IN_PATH = cfg.out_dir("rq1") / "seed_means" / "config_seed_means.csv"
    OUT_DIR = cfg.out_dir("rq1") / "multiseed_selection"


_bind_paths(cfgmod.load())

def _group_rows(group: str, model: str, dataset: str, rows: list) -> list:
    import numpy as np
    configs = sorted({r["config"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    V = np.full((len(configs), len(seeds)), np.nan)
    T = np.full((len(configs), len(seeds)), np.nan)
    for r in rows:
        i, j = configs.index(r["config"]), seeds.index(int(r["seed"]))
        V[i, j], T[i, j] = float(r["val"]), float(r["test"])
    oracle = T.max(axis=0)

    def rel(c, j):
        return 100.0 * (oracle[j] - T[c, j]) / oracle[j] if oracle[j] > 0 else 0.0

    out = []
    for j, t in enumerate(seeds):
        others = [i for i in range(len(seeds)) if i != j]
        row = {"group": group, "model": model, "dataset": dataset, "eval_seed": t,
               "same_seed": rel(int(V[:, j].argmax()), j)}
        for m in range(1, len(others) + 1):
            vals = [rel(int(V[:, list(M)].mean(axis=1).argmax()), j)
                    for M in itertools.combinations(others, m)]
            row[f"m{m}"] = float(np.mean(vals))
        row["test_floor"] = rel(int(T[:, others].mean(axis=1).argmax()), j)
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    min_n = cfg.thresholds.get("min_n", 10)
    per_path = OUT_DIR / "multiseed_per_eval_seed.csv"
    sum_path = OUT_DIR / "multiseed_summary.csv"
    test_path = OUT_DIR / "multiseed_test.csv"
    if skip.already_done(per_path, sum_path, test_path, force=args.force):
        print(f"13_build_multiseed_selection.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "scipy"], cfg)
    import numpy as np

    with open(IN_PATH) as f:
        means = list(csv.DictReader(f))
    per_rows = []
    for (model, dataset, protocol) in cfgmod.discover_groups(cfg):
        group = cfgmod.group_name(model, dataset, protocol)
        rows = [r for r in means if r["group"] == group]
        if rows:
            per_rows += _group_rows(group, model, dataset, rows)

    value_cols = [c for c in per_rows[0] if c not in ("group", "model", "dataset", "eval_seed")]
    summary = []
    for group in dict.fromkeys(r["group"] for r in per_rows):
        g = [r for r in per_rows if r["group"] == group]
        summary.append({"group": group, "model": g[0]["model"], "dataset": g[0]["dataset"],
                        "n_eval_seeds": len(g),
                        **{c: float(np.mean([r[c] for r in g])) for c in value_cols}})
    summary.append({"group": "POOLED", "model": "", "dataset": "", "n_eval_seeds": len(per_rows),
                    **{c: float(np.mean([r[c] for r in per_rows])) for c in value_cols}})

    last = f"m{max(int(c[1:]) for c in value_cols if c.startswith('m'))}"
    diffs = np.array([r["m1"] - r[last] for r in per_rows])
    test = {"comparison": f"m1 > {last}", "n": len(diffs),
            "n_improved": int((diffs > 0).sum()), "n_worse": int((diffs < 0).sum()),
            "p_wilcoxon": dstats.wilcoxon_greater(diffs, min_n),
            "rank_biserial": dstats.wilcoxon_rank_biserial(diffs, min_n)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((per_path, per_rows), (sum_path, summary), (test_path, [test])):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    for r in summary:
        print(f"{r['group']:45s} same={r['same_seed']:6.2f} m1={r['m1']:6.2f} "
              f"{last}={r[last]:6.2f} floor={r['test_floor']:6.2f}")
    print(test)
    return 0


if __name__ == "__main__":
    sys.exit(main())
