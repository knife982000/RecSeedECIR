#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/04_build_h4_rank_persistence.py — H4: tail divergence.
Do items that persist across >=2 of a user's 10 seeds sit at BETTER (smaller) list positions
than that user's seed-unique items?

Unlike H1-H3 (repo-root divergence_analysis.py, already computed), there is no precomputed
CSV for this anywhere in the repo -- this script reads results/{group}/{config}/recs_*.csv
directly (common/divergence_io.py) and computes it fresh, entirely within this project tree.
See rq2_mechanism's own README note for why H4-H7 live here rather than being added to the
repo-root script.

Per user: counts[i] and rank_sum[i] accumulated over every (seed, position, item) occurrence
in that user's pooled top-k lists across all seeds; persistent = items with count>=2, unique =
count==1; rank_persist / rank_unique = that user's mean, over each bucket, of the item's own
mean rank across the seeds it appeared in. Per-user paired one-sided Wilcoxon on
(rank_unique - rank_persist), i.e. H4: median diff > 0 (persistent items rank better). Uses
ONLY the recommendation lists -- no ground truth needed, since this is about rank position,
not relevance.

Per config, then pooled per user (that user's diff averaged across the configs that
contributed one) and tested once -- same "users are the independent unit, configs pooled by
per-user averaging" convention divergence_analysis.py's own H1-H3 docstring describes.

Also builds a position-resolved shape figure: for every raw (seed, user, position) occurrence,
the item at that position inherits its (user, item) pair's persistent/unique label (same
count>=2 criterion as the paired test above), and P(occurrence is persistent) is computed per
list position (1..k), per config, then averaged across a group's configs -- the same "config is
the independent draw, curve = mean across configs" convention common/decile_curve.py's own
h1_decile_curve.pdf already uses (reused here unmodified for the rendering, with a custom
1..k x-tick-label override since these are list positions, not a 0-indexed decile). This shows
*where* in the list persistence breaks down, complementing the single pooled median-diff number
above.

Output:
  h4_summary.csv        one row per group (the group's pooled test): n_users, median_diff,
                         rank_biserial, p_wilcoxon, significant
  h4_summary.tex         condensed LaTeX table, same rows
  h4_position_curve.pdf  one combined figure, one panel per dataset, one line per model:
                         P(item occurrence is cross-seed-persistent) vs. list position (1..k),
                         each group's configs averaged together

Usage:
    python3 04_build_h4_rank_persistence.py
    python3 04_build_h4_rank_persistence.py --config ../../config_test.yaml   # 1 group, quick
    python3 04_build_h4_rank_persistence.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import decile_curve                                 # noqa: E402
from common import divergence_io as dio                        # noqa: E402
from common import divergence_stats as dstats                  # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


def _per_user_rank_diffs(seed_recs: dict, k: int) -> dict:
    """-> {user_id: rank_unique - rank_persist}, for users who have both
    >=1 persistent and >=1 seed-unique item in their pooled top-k lists."""
    seeds = sorted(seed_recs)
    common = dio.common_users(seed_recs)
    out = {}
    for uid in common:
        counts, rank_sum = Counter(), Counter()
        for s in seeds:
            for pos, item in enumerate(seed_recs[s][uid][:k], start=1):
                counts[item] += 1
                rank_sum[item] += pos
        pers = [i for i, c in counts.items() if c >= 2]
        uniq = [i for i, c in counts.items() if c == 1]
        if not pers or not uniq:
            continue
        rank_persist = sum(rank_sum[i] / counts[i] for i in pers) / len(pers)
        rank_unique = sum(rank_sum[i] / counts[i] for i in uniq) / len(uniq)
        out[uid] = rank_unique - rank_persist
    return out


def _config_position_frac_shared(seed_recs: dict, k: int) -> dict:
    """-> {position(1..k): frac_shared} for this config: every raw (seed, user, position)
    occurrence's item inherits its (user, item) pair's persistent/unique label (count>=2
    across that user's seeds -> persistent, same classification _per_user_rank_diffs uses),
    then frac_shared[p] = n_persistent_occurrences_at_p / n_total_occurrences_at_p. NaN for a
    position with zero occurrences (shouldn't happen with k<=list length, kept defensive)."""
    seeds = sorted(seed_recs)
    common = dio.common_users(seed_recs)
    n_persist, n_total = Counter(), Counter()
    for uid in common:
        counts = Counter()
        for s in seeds:
            for item in seed_recs[s][uid][:k]:
                counts[item] += 1
        for s in seeds:
            for pos, item in enumerate(seed_recs[s][uid][:k], start=1):
                n_total[pos] += 1
                if counts[item] >= 2:
                    n_persist[pos] += 1
    return {p: (n_persist[p] / n_total[p] if n_total[p] else float("nan"))
            for p in range(1, k + 1)}


def _process_group(payload: tuple) -> tuple:
    results_dir, model, dataset, protocol, k, alpha, min_n = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    row = {"group": group, "model": model, "dataset": dataset,
          "n_users": 0, "median_diff": float("nan"), "rank_biserial": float("nan"),
          "p_wilcoxon": float("nan"), "significant": False}
    per_config_frac = {p: [] for p in range(1, k + 1)}
    if not gdir.is_dir():
        return row, per_config_frac

    import numpy as np
    pooled = defaultdict(list)  # uid -> [diff per config]
    for config in dio.discover_configs(gdir):
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}
        for uid, diff in _per_user_rank_diffs(seed_recs, k).items():
            pooled[uid].append(diff)
        for pos, frac in _config_position_frac_shared(seed_recs, k).items():
            if frac == frac:  # skip NaN
                per_config_frac[pos].append(frac)
        del seed_recs

    if not pooled:
        return row, per_config_frac
    diffs = np.array([np.mean(v) for v in pooled.values()])
    p = dstats.wilcoxon_greater(diffs, min_n)
    row.update({
        "n_users": len(diffs),
        "median_diff": float(np.median(diffs)),
        "rank_biserial": dstats.wilcoxon_rank_biserial(diffs, min_n),
        "p_wilcoxon": p,
        "significant": bool(p == p and p < alpha),
    })
    return row, per_config_frac


def _table_tex(rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 04_build_h4_rank_persistence.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H4 (rank persistence): per-user mean list rank of cross-seed-persistent "
        r"items vs. seed-unique items. One-sided paired Wilcoxon "
        r"(rank$_{\mathrm{unique}}$ $-$ rank$_{\mathrm{persist}}$ $>$ 0, i.e. persistent "
        r"items rank better), pooled across each group's configs. $^*$ marks $p < %.2f$.}"
        % alpha,
        r"\label{tab:h4_rank_persistence}",
        r"\small",
        r"\begin{tabular}{@{}llrrrl@{}}",
        r"\toprule",
        r"Model & Dataset & $n$ users & Median diff & $r_{rb}$ & $p$\\",
        r"\midrule",
    ]
    for r in rows:
        p_str = "n/a" if r["p_wilcoxon"] != r["p_wilcoxon"] else f"{r['p_wilcoxon']:.2e}" + ("$^*$" if r["significant"] else "")
        lines.append(f"{r['model']} & {_stylize_dataset(r['dataset'])} & {r['n_users']:,} & "
                    f"{r['median_diff']:+.3f} & {r['rank_biserial']:+.3f} & {p_str}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    alpha = cfg.thresholds.get("alpha", 0.05)
    min_n = cfg.thresholds.get("min_n", 10)
    k = cfg.k or 10
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"04_build_h4_rank_persistence.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h4_rank_persistence")
    csv_path = out_dir / "h4_summary.csv"
    tex_path = out_dir / "h4_summary.tex"
    fig_path = out_dir / "h4_position_curve.pdf"
    if skip.already_done(csv_path, tex_path, fig_path, force=args.force):
        print(f"04_build_h4_rank_persistence.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy", "matplotlib"], cfg)  # matplotlib: position-curve figure

    payloads = [(cfg.paths["results_dir"], model, dataset, protocol, k, alpha, min_n)
               for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="04_build_h4_rank_persistence.py: per-group raw-recs scan")
    rows = [r for r, _ in results]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    tex_path.write_text(_table_tex(rows, alpha))
    print(f"wrote {tex_path}")

    group_pos_values = {
        r["group"]: {pos - 1: vals for pos, vals in per_config_frac.items()}
        for r, per_config_frac in results
    }
    datasets_in_order = list(dict.fromkeys(d for (_m, d, _p) in groups))
    decile_curve.build_figure(
        groups, datasets_in_order, group_pos_values, fig_path,
        y_label="P(item occurrence is cross-seed-shared)",
        x_label="List position",
        suptitle="H4: cross-seed item persistence by list position",
        group_name_fn=cfgmod.group_name, stylize_dataset=_stylize_dataset,
        x_tick_labels=[str(i) for i in range(1, k + 1)],
    )
    print(f"wrote {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
