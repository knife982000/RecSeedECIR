#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/09_build_best_config_stability.py — is validation-based
hyperparameter selection itself stable across seeds? For each group, for each of its 10 model
seeds independently, finds the winning config -- argmax over that group's whole hyperparameter
grid of best_valid_result[cfg.metrics.primary] for that seed -- then asks how consistent that
per-seed winner is: does the SAME config win on every seed, or does the "best" hyperparameter
choice itself change depending on which seed happened to be used for selection?

This is a different, more literal question than 04_build_regret_tables.py/
06_copy_cross_test_summary.py's cross-regret (which measures the PERFORMANCE GAP between
selecting on one seed and evaluating on another) or 08_build_val_test_seed_figure.py's crossing
percentage (which measures whether the full pairwise seed RANKING is preserved val->test). Here
the question is narrower and more concrete: literally, which single config does validation
pick, and does that answer change if you just resample the seed?

Reads results/{group}/{config}/summary_{config}.jsonl directly (one JSON record per seed,
written by run_seeds.py; only best_valid_result is used here -- test_result is irrelevant to
this question, which is purely about the validation-side selection decision). Per-group loading
runs across a thread pool (common/parallel.py) -- small file reads, not CPU-bound, same
reasoning 04_build_regret_tables.py's and 08_build_val_test_seed_figure.py's own docstrings
give for using threads over processes here.

Output:
  best_config_stability.csv    one row per group: n_configs, n_seeds, n_distinct_winners,
                                mode_config, mode_count, consistency_pct (mode_count/n_seeds).
                                mode_config lists every config tied for the highest per-seed
                                win count, comma-separated, rather than arbitrarily picking one
                                (a tie for the mode is common here, not a rare edge case, given
                                only 10 seeds to split across a group's whole config grid).
  best_config_stability.tex    condensed LaTeX table, same rows
  best_config_per_seed.csv     one row per (group, seed): winning_config, val_score -- the
                                intermediate per-seed winner detail behind the summary

Usage:
    python3 09_build_best_config_stability.py
    python3 09_build_best_config_stability.py --config ../../config_test.yaml   # 1 group, quick
    python3 09_build_best_config_stability.py --force
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


def _config_sort_key(config: str) -> tuple:
    """Ascending by embedded numbers: first number, tie-break by second, then third -- same
    convention as 08_build_val_test_seed_figure.py's own _config_sort_key (kept duplicated
    here rather than imported, per this project's per-script self-containment convention)."""
    return tuple(int(n) for n in re.findall(r"\d+", config))


def _discover_configs(gdir: Path) -> list:
    if not gdir.is_dir():
        return []
    names = [d.name for d in gdir.iterdir() if d.is_dir() and any(d.glob("summary_*.jsonl"))]
    return sorted(names, key=_config_sort_key)


def _load_seed_val(gdir: Path, config: str, metric: str) -> dict:
    """-> {model_seed: val_score} for one config."""
    f = gdir / config / f"summary_{config}.jsonl"
    if not f.exists():
        return {}
    out = {}
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            val = rec.get("best_valid_result", {}).get(metric)
            if val is not None:
                out[rec["model_seed"]] = val
    return out


def _process_group(payload: tuple) -> tuple:
    """Returns (summary_row, per_seed_rows)."""
    results_dir, model, dataset, protocol, metric = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    summary_row = {"group": group, "model": model, "dataset": dataset,
                   "n_configs": 0, "n_seeds": 0, "n_distinct_winners": 0,
                   "mode_config": "", "mode_count": 0, "consistency_pct": float("nan")}
    configs = _discover_configs(gdir)
    if not configs:
        return summary_row, []

    seed_config_val: dict = {}
    for config in configs:
        for seed, val in _load_seed_val(gdir, config, metric).items():
            seed_config_val.setdefault(seed, {})[config] = val

    winner_per_seed = {}
    for seed, cv in seed_config_val.items():
        if cv:
            winner_per_seed[seed] = max(cv, key=cv.get)

    n_seeds = len(winner_per_seed)
    summary_row["n_configs"] = len(configs)
    summary_row["n_seeds"] = n_seeds
    if not winner_per_seed:
        return summary_row, []

    counts = Counter(winner_per_seed.values())
    # Counter.most_common(1) silently breaks ties by insertion order -- with often only 2-3
    # wins separating configs across just 10 seeds (see e.g. NeuMF/steam-merged: 7 distinct
    # winners out of 10 seeds, so pigeonhole alone guarantees repeats), a tie for the mode is
    # common here, not a rare edge case. Report every config tied for the max count instead of
    # arbitrarily picking one.
    mode_count = max(counts.values())
    tied = sorted((c for c, n in counts.items() if n == mode_count), key=_config_sort_key)
    mode_config = ",".join(tied)
    summary_row.update({
        "n_distinct_winners": len(counts),
        "mode_config": mode_config, "mode_count": mode_count,
        "consistency_pct": mode_count / n_seeds * 100,
    })

    per_seed_rows = [
        {"group": group, "model": model, "dataset": dataset, "seed": seed,
         "winning_config": winner, "val_score": seed_config_val[seed][winner]}
        for seed, winner in sorted(winner_per_seed.items())
    ]
    return summary_row, per_seed_rows


def _table_tex(rows: list) -> str:
    lines = [
        r"% auto-generated by 09_build_best_config_stability.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Best-configuration stability: for each group, the config that wins on "
        r"validation (argmax of the group's own hyperparameter grid) is found independently "
        r"per model seed. $n_{\text{distinct}}$: how many different configs win across the "
        r"10 seeds (1 = perfectly stable selection). Consistency: the fraction of seeds whose "
        r"winner matches the most frequently selected (mode) config.}",
        r"\label{tab:best_config_stability}",
        r"\small",
        r"\begin{tabular}{@{}llrrrl@{}}",
        r"\toprule",
        r"Model & Dataset & $n$ configs & $n_{\text{distinct}}$ & Consistency & Mode config\\",
        r"\midrule",
    ]
    for r in rows:
        cons = "n/a" if r["consistency_pct"] != r["consistency_pct"] else f"{r['consistency_pct']:.0f}\\%"
        lines.append(f"{r['model']} & {_stylize_dataset(r['dataset'])} & {r['n_configs']} & "
                    f"{r['n_distinct_winners']} & {cons} & "
                    f"{r['mode_config'].replace('_', chr(92) + '_')}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"09_build_best_config_stability.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "best_config_stability")
    csv_path = out_dir / "best_config_stability.csv"
    tex_path = out_dir / "best_config_stability.tex"
    per_seed_path = out_dir / "best_config_per_seed.csv"
    if skip.already_done(csv_path, tex_path, per_seed_path, force=args.force):
        print(f"09_build_best_config_stability.py: already computed, skipping ({out_dir})")
        return 0

    results_dir = cfg.paths["results_dir"]
    payloads = [(results_dir, model, dataset, protocol, metric)
               for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=False,
                                    desc="09_build_best_config_stability.py: per-group jsonl scan")
    rows = [r for r, _ in results]
    per_seed_rows = [row for _, rows_ in results for row in rows_]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    with open(per_seed_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)
    print(f"wrote {per_seed_path}")

    tex_path.write_text(_table_tex(rows))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
