#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/11_build_config_seed_means.py — one table with the validation
and test value of cfg.metrics.primary (nDCG@10) for every (group, config, model seed), plus the
full 10x10 val->test cross-seed regret matrix of every group. Scripts 12-14 in this folder read
these two CSVs instead of re-scanning results/.

The numbers are computed exactly as the repo-root crossregret_test.py computes them (its
load_group_means() and compute_regret_matrix() are imported, not re-implemented): per-user
metrics_{config}_seed_{N}.csv / metrics_val_{config}_seed_{N}.csv are averaged at full float64
precision (summary_*.jsonl is not used because RecBole rounds it to 4 decimals, which creates
ties on Amazon, where nDCG@10 is ~0.004). chosen(s) = argmax_c val(c, s); oracle(t) =
max_c test(c, t); regret(s, t) = oracle(t) - test(chosen(s), t), relative regret in % of
oracle(t). As a consistency check, the per-group diagonal / off-diagonal means are compared
against ecir_paper's copy of crossregret_test/summary.csv and any mismatch is printed.

Output (ecir_paper/rq1_generality/output/seed_means/):
  config_seed_means.csv   group, model, dataset, config, seed, val, test
  regret_matrix.csv       group, model, dataset, sel_seed, eval_seed, chosen_config,
                          oracle_config, regret_abs, regret_rel_pct

Usage:
    python3 11_build_config_seed_means.py
    python3 11_build_config_seed_means.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]                  # repository root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import parallel                                      # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global OUT_DIR
    OUT_DIR = cfg.out_dir("rq1") / "seed_means"


_bind_paths(cfgmod.load())

def _process_group(payload: tuple) -> tuple:
    results_dir, model, dataset, protocol, metric = payload
    sys.path.insert(0, str(REPO_ROOT))
    import crossregret_test as crt  # repo-root script; importing it has no side effects

    group = cfgmod.group_name(model, dataset, protocol)
    data = crt.load_group_means(results_dir / group, metric)
    mean_rows = [{"group": group, "model": model, "dataset": dataset, "config": c,
                  "seed": s, "val": v["val"], "test": v["test"]}
                 for c, per_seed in sorted(data.items()) for s, v in sorted(per_seed.items())]
    seeds, regret_abs, regret_rel = crt.compute_regret_matrix(data)
    chosen = {}
    for s in seeds:
        vals = {c: d[s]["val"] for c, d in data.items() if s in d}
        chosen[s] = max(vals, key=vals.get)
    oracle = {}
    for t in seeds:
        tests = {c: d[t]["test"] for c, d in data.items() if t in d}
        oracle[t] = max(tests, key=tests.get)
    regret_rows = [{"group": group, "model": model, "dataset": dataset, "sel_seed": s,
                    "eval_seed": t, "chosen_config": chosen[s], "oracle_config": oracle[t],
                    "regret_abs": regret_abs[(s, t)], "regret_rel_pct": regret_rel[(s, t)]}
                   for (s, t) in sorted(regret_abs)]
    return mean_rows, regret_rows


def _check_against_summary(regret_rows: list, summary_csv: Path) -> None:
    import numpy as np
    if not summary_csv.exists():
        print(f"(no {summary_csv} to cross-check against)")
        return
    with open(summary_csv) as f:
        ref = {r["group"]: r for r in csv.DictReader(f)}
    groups = sorted({r["group"] for r in regret_rows})
    for g in groups:
        rows = [r for r in regret_rows if r["group"] == g]
        seeds = sorted({r["eval_seed"] for r in rows})
        diag = np.mean([r["regret_rel_pct"] for r in rows if r["sel_seed"] == r["eval_seed"]])
        off = np.mean([np.mean([r["regret_rel_pct"] for r in rows
                                if r["eval_seed"] == t and r["sel_seed"] != t]) for t in seeds])
        if g in ref:
            d_ref = float(ref[g]["mean_diag_rel_pct"])
            o_ref = float(ref[g]["mean_offdiag_rel_pct"])
            ok = abs(diag - d_ref) < 1e-9 and abs(off - o_ref) < 1e-9
            print(f"{'OK ' if ok else 'MISMATCH'} {g}: diag {diag:.4f} (ref {d_ref:.4f}), "
                  f"offdiag {off:.4f} (ref {o_ref:.4f})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    metric = cfg.metrics.get("primary", "ndcg@10")
    groups = cfgmod.discover_groups(cfg)
    means_path = OUT_DIR / "config_seed_means.csv"
    regret_path = OUT_DIR / "regret_matrix.csv"
    if skip.already_done(means_path, regret_path, force=args.force):
        print(f"11_build_config_seed_means.py: already computed, skipping ({OUT_DIR})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    payloads = [(cfg.paths["results_dir"], m, d, p, metric) for (m, d, p) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="11_build_config_seed_means.py: per-group metrics scan")
    mean_rows = [r for rows, _ in results for r in rows]
    regret_rows = [r for _, rows in results for r in rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((means_path, mean_rows), (regret_path, regret_rows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")

    _check_against_summary(regret_rows, cfg.out_dir("rq1", "cross_test", "summary.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
