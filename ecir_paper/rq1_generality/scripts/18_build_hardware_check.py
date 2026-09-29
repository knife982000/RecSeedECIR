#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/18_build_hardware_check.py — which GPU type trained each run, and
does the GPU type explain the cross-seed effect of RQ1?

Reads the "gpu" field that run_seeds.py writes into every record of
results/{group}/{config}/summary_{config}.jsonl. A (config, seed) can have several records when a
run failed and was repeated; the last record without an "error" field and with a "test_result" is
the one whose metrics_*.csv files were kept (run_seeds.py skips seeds whose metrics file exists).

Per group it reports the GPU types and counts, the seeds whose ten-or-so configurations did not all
run on one GPU type, and the configurations whose ten seeds did not. Two checks follow:
  1. same- vs. cross-GPU regret: in groups where every seed ran on a single GPU type and more
     than one type occurs, the off-diagonal relative regret of regret_matrix.csv
     (11_build_config_seed_means.py) is averaged separately over (selection seed, evaluation seed)
     pairs that ran on the same GPU type and on different types. If the GPU type drove the
     cross-seed effect, cross-GPU pairs would show the larger regret.
  2. GPU shift: test NDCG@10 of every run minus its configuration's mean over the ten seeds
     (config_seed_means.csv), averaged per GPU type, with a Kruskal-Wallis test across types.
  3. Single-GPU subsets: for every mixed group and GPU type, the seeds whose runs of ALL
     configurations used that type (at least three seeds). On the regret matrix restricted to
     those seeds, the same-seed and cross-seed relative regret and the exact one-sided
     matching-permutation p-value over all k! matchings (same test as
     17_build_rq1_inference.py: share of matchings whose matched sum is <= the diagonal sum).

Output (ecir_paper/rq1_generality/output/hardware/):
  gpu_per_run.csv       group, config, seed, gpu
  gpu_summary.csv       one row per group: GPU types and counts, mixed seeds/configs, check 1 and 2
  gpu_single_type_subsets.csv   check 3: group, gpu, seeds, same_rel, cross_rel, perm_p

Usage:
    python3 18_build_hardware_check.py
    python3 18_build_hardware_check.py --force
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


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global RQ1_OUT, OUT_DIR
    RQ1_OUT = cfg.out_dir("rq1")
    OUT_DIR = RQ1_OUT / "hardware"


_bind_paths(cfgmod.load())

def _runs(group_dir: Path) -> dict:
    gpu = {}
    for f in sorted(group_dir.glob("*/summary_*.jsonl")):
        config = f.parent.name
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") or "test_result" not in rec:
                continue
            gpu[(config, int(rec["model_seed"]))] = str(rec.get("gpu"))
    return gpu


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / "gpu_per_run.csv", OUT_DIR / "gpu_summary.csv",
            OUT_DIR / "gpu_single_type_subsets.csv"]
    if skip.already_done(*outs, force=args.force):
        print(f"18_build_hardware_check.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np
    import pandas as pd
    from scipy import stats

    regret = pd.read_csv(RQ1_OUT / "seed_means" / "regret_matrix.csv")
    means = pd.read_csv(RQ1_OUT / "seed_means" / "config_seed_means.csv")
    per_run, summary, subsets = [], [], []
    for (model, dataset, protocol) in cfgmod.discover_groups(cfg):
        group = cfgmod.group_name(model, dataset, protocol)
        gpu = _runs(cfg.paths["results_dir"] / group)
        per_run += [{"group": group, "config": c, "seed": s, "gpu": g}
                    for (c, s), g in sorted(gpu.items())]
        per_seed, per_cfg = defaultdict(set), defaultdict(set)
        for (c, s), g in gpu.items():
            per_seed[s].add(g)
            per_cfg[c].add(g)
        types = Counter(gpu.values())
        row = {"group": group, "model": model, "dataset": dataset, "n_runs": len(gpu),
               "gpu_types": ";".join(f"{k}:{v}" for k, v in sorted(types.items())),
               "n_gpu_types": len(types),
               "seeds_mixed": sum(len(v) > 1 for v in per_seed.values()),
               "configs_mixed": sum(len(v) > 1 for v in per_cfg.values()),
               "seed_gpu": ";".join(f"{s}:{'/'.join(sorted(v))}" for s, v in sorted(per_seed.items())),
               "same_gpu_offdiag_rel": "", "cross_gpu_offdiag_rel": "",
               "n_same_gpu_cells": "", "n_cross_gpu_cells": "",
               "gpu_shift": "", "kruskal_p": ""}
        if len(types) > 1 and row["seeds_mixed"] == 0:
            sg = {s: next(iter(v)) for s, v in per_seed.items()}
            off = regret[(regret["group"] == group) & (regret["sel_seed"] != regret["eval_seed"])]
            same = off[[sg[a] == sg[b] for a, b in zip(off["sel_seed"], off["eval_seed"])]]
            diff = off[[sg[a] != sg[b] for a, b in zip(off["sel_seed"], off["eval_seed"])]]
            row.update({"same_gpu_offdiag_rel": same["regret_rel_pct"].mean(),
                        "cross_gpu_offdiag_rel": diff["regret_rel_pct"].mean(),
                        "n_same_gpu_cells": len(same), "n_cross_gpu_cells": len(diff)})
        if len(types) > 1:
            m = means[means["group"] == group].copy()
            m["centered"] = m["test"] - m.groupby("config")["test"].transform("mean")
            m["gpu"] = [gpu.get((c, int(s))) for c, s in zip(m["config"], m["seed"])]
            by = m.groupby("gpu")["centered"]
            row["gpu_shift"] = ";".join(f"{k}:{v:+.6f}(n={n})" for (k, v), n in
                                        zip(by.mean().items(), by.size()))
            samples = [g["centered"].to_numpy() for _, g in m.groupby("gpu") if len(g) > 1]
            if len(samples) > 1:
                row["kruskal_p"] = float(stats.kruskal(*samples).pvalue)
            row["within_config_sd_median"] = float(
                m.groupby("config")["test"].std(ddof=1).median())
        if len(types) > 1:
            for gtype in sorted(types):
                seeds_t = sorted(s for s, v in per_seed.items() if v == {gtype})
                if len(seeds_t) < 3:
                    continue
                g = regret[regret["group"] == group]
                M = (g.pivot(index="sel_seed", columns="eval_seed", values="regret_rel_pct")
                     .loc[seeds_t, seeds_t].to_numpy())
                k = len(seeds_t)
                same = float(np.trace(M) / k)
                cross = float(np.mean([np.mean([M[a, b] for a in range(k) if a != b])
                                       for b in range(k)]))
                obs = np.trace(M)
                count, total = 0, 0
                for perm in itertools.permutations(range(k)):
                    total += 1
                    count += int(M[list(perm), list(range(k))].sum() <= obs + 1e-12)
                subsets.append({"group": group, "gpu": gtype,
                                "seeds": ";".join(str(s) for s in seeds_t), "n_seeds": k,
                                "same_rel": same, "cross_rel": cross, "perm_p": count / total,
                                "n_matchings": total})
                print("single-GPU subset:", subsets[-1])
        summary.append(row)
        print({k: row[k] for k in ("group", "gpu_types", "seeds_mixed", "configs_mixed",
                                   "same_gpu_offdiag_rel", "cross_gpu_offdiag_rel",
                                   "gpu_shift", "kruskal_p")})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((OUT_DIR / "gpu_per_run.csv", per_run), (OUT_DIR / "gpu_summary.csv", summary),
                       (OUT_DIR / "gpu_single_type_subsets.csv", subsets)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")
    _ = np
    return 0


if __name__ == "__main__":
    sys.exit(main())
