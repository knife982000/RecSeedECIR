#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/04_build_segment_best_config_table.py — grounds RQ1/03's
regret PERCENTAGES in real metric values: for each (dataset, model, segment) -- Niche, Diverse,
Blockbuster-focused, plus a "General" row using every evaluated user, unsegmented -- which
hyperparameter config actually performs best on that segment's test users, and how stable is
that config's own test score across the 10 model seeds?

Unlike every other rq1_generality/rq3_distribution script, this one does NOT read a
precomputed analysis/analysis_per_group CSV -- no existing output stores "mean test metric per
config, filtered to one user segment" -- so it reads the raw per-user
results/{group}/{config}/metrics_{config}_seed_{N}.csv files directly (the same files
analyze_per_group.py itself reads to produce analysis_per_group/), and computes:

  for each (group, config, segment):
      per_seed_segment_mean = mean(metric column, restricted to that segment's user_ids)
      (10 such values, one per seed)
  then, per (group, segment):
      best_config = argmax over configs of mean(per_seed_segment_mean)
      report best_config's mean_test / std_test across its 10 per-seed segment means,
      alongside n_users (that segment's evaluated-user count) and n_seeds

Segment membership comes from user_groups/{dataset}_{protocol}.json (config.yaml's `segments`
mapping bridges its "group" field values to the analysis_per_group/ directory-name convention).
"General" uses every user_id present in the metrics file (no filter), matching what a plain,
unsegmented best-config-by-test-score table would show.

Also runs a Jonckheere-Terpstra test per group: unlike 02's Kruskal-Wallis (an omnibus test --
"do the three segments differ at all," no direction assumed), Jonckheere-Terpstra tests a
specific ORDERED alternative -- here, that test-metric values increase monotonically
Niche < Diverse < Blockbuster-focused, i.e. that Blockbuster-focused > Diverse > Niche. It is
applied to the single "General" (unsegmented) best config's per-seed values, split by segment
-- not each segment's own separately-best config -- so the test reflects the one model a
practitioner would actually deploy, rather than three different hypothetical configs each
cherry-picked to look best for its own segment (which would bias the comparison toward finding
a gap). scipy has no built-in Jonckheere-Terpstra, so it's implemented directly below (normal
approximation, no tie correction -- ties in continuous per-seed metric means are vanishingly
unlikely, so this is standard practice, not a shortcut).

Output:
  segment_best_config.csv   one row per (group, segment) -- 12 groups x 4 rows (3 segments +
                             General) = 48 rows for the full config. Every row in a group also
                             carries that group's Jonckheere-Terpstra jt_stat/jt_z/jt_p/
                             jt_significant/jt_config (same convention as 02's repeated
                             kruskal_* columns -- the test is per-group, not per-segment).
  segment_best_config.tex   condensed LaTeX table, same rows, one table per dataset (3 tables
                             + an index) so each fits comfortably in a column, plus the
                             Jonckheere-Terpstra p-value once per group

Usage:
    python3 04_build_segment_best_config_table.py
    python3 04_build_segment_best_config_table.py --config ../../config_test.yaml   # 1 group, quick
    python3 04_build_segment_best_config_table.py --force
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


def _discover_configs(group_dir: Path) -> list:
    return sorted(d.name for d in group_dir.iterdir()
                 if d.is_dir() and any(d.glob("metrics_*_seed_*.csv")))


def _find_seed_files(config_dir: Path, config: str) -> dict:
    seeds = {}
    for f in sorted(config_dir.glob(f"metrics_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def _jonckheere_terpstra(ordered_groups: list) -> tuple:
    """Jonckheere-Terpstra test for a monotonic increasing trend across k
    independent ordered groups (`ordered_groups[0]` hypothesized smallest,
    `ordered_groups[-1]` hypothesized largest). Returns (J, z, p) for the
    one-sided alternative "there IS such an increasing trend".

    J = sum over every ordered pair of groups (i < j) of the count of
    (x in group_i, y in group_j) pairs with x < y -- the same "concordant
    pair count" a Mann-Whitney U statistic uses for two groups, generalized
    to k ordered groups. Under the null (no trend, exchangeable groups), J
    is asymptotically normal with:
        E[J]   = (N^2 - sum(n_i^2)) / 4
        Var[J] = (N^2*(2N+3) - sum(n_i^2*(2*n_i+3))) / 72
    No tie correction is applied (see module docstring)."""
    import numpy as np
    k = len(ordered_groups)
    n = [len(g) for g in ordered_groups]
    N = sum(n)
    if N == 0 or any(x == 0 for x in n):
        return float("nan"), float("nan"), float("nan")

    J = 0
    for i in range(k):
        gi = np.asarray(ordered_groups[i])
        for j in range(i + 1, k):
            gj = np.asarray(ordered_groups[j])
            J += int(np.sum(gi[:, None] < gj[None, :]))

    mean_j = (N ** 2 - sum(x ** 2 for x in n)) / 4
    var_j = (N ** 2 * (2 * N + 3) - sum(x ** 2 * (2 * x + 3) for x in n)) / 72
    if var_j <= 0:
        return float(J), float("nan"), float("nan")

    from scipy import stats as sp_stats
    z = (J - mean_j) / (var_j ** 0.5)
    p = float(sp_stats.norm.sf(z))
    return float(J), float(z), p


def _process_group(payload: tuple) -> list:
    (results_dir, user_groups_dir, model, dataset, protocol, metric,
     seg_slugs, seg_json_labels, alpha) = payload
    import pandas as pd

    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    if not gdir.is_dir():
        return []

    ug_path = user_groups_dir / f"{dataset}_{protocol}.json"
    seg_of_user = {}
    if ug_path.exists():
        users = json.load(open(ug_path))["users"]
        label_to_slug = {v: k for k, v in seg_json_labels.items()}
        seg_of_user = {uid: label_to_slug.get(rec["group"]) for uid, rec in users.items()}

    configs = _discover_configs(gdir)
    if not configs:
        return []

    # config -> segment_slug_or_"general" -> list of per-seed segment-means
    per_config = {c: {s: [] for s in seg_slugs + ["general"]} for c in configs}
    n_users_by_seg = {s: 0 for s in seg_slugs + ["general"]}

    for config in configs:
        cdir = gdir / config
        seed_files = _find_seed_files(cdir, config)
        for seed, f in seed_files.items():
            df = pd.read_csv(f, dtype={"user_id": str}, usecols=["user_id", metric])
            per_config[config]["general"].append(float(df[metric].mean()))
            if seed == min(seed_files):
                n_users_by_seg["general"] = len(df)
            if seg_of_user:
                df["_seg"] = df["user_id"].map(seg_of_user)
                for seg in seg_slugs:
                    sub = df[df["_seg"] == seg]
                    per_config[config][seg].append(float(sub[metric].mean()) if len(sub) else float("nan"))
                    if seed == min(seed_files):
                        n_users_by_seg[seg] = len(sub)

    best_by_seg = {}  # seg -> (best_config, best_mean, best_std, best_n)
    for seg in seg_slugs + ["general"]:
        best_config, best_mean, best_std, best_n = None, float("-inf"), float("nan"), 0
        for config in configs:
            vals = [v for v in per_config[config][seg] if v == v]  # drop NaN
            if not vals:
                continue
            m = sum(vals) / len(vals)
            if m > best_mean:
                sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
                best_config, best_mean, best_std, best_n = config, m, sd, len(vals)
        best_by_seg[seg] = (best_config, best_mean, best_std, best_n)

    # Jonckheere-Terpstra: does the single "General" (unsegmented) best
    # config's own test score, split by segment, increase
    # Niche < Diverse < Blockbuster-focused? Uses that ONE config's raw
    # per-seed segment values (already computed above), not each segment's
    # own separately-best config -- see module docstring for why.
    general_best_config = best_by_seg["general"][0]
    jt_stat = jt_z = jt_p = float("nan")
    jt_significant = False
    if general_best_config is not None:
        ordered = [[v for v in per_config[general_best_config][s] if v == v]
                  for s in seg_slugs]
        if all(len(o) > 0 for o in ordered):
            jt_stat, jt_z, jt_p = _jonckheere_terpstra(ordered)
            jt_significant = bool(jt_p == jt_p and jt_p < alpha)

    rows = []
    for seg in seg_slugs + ["general"]:
        best_config, best_mean, best_std, best_n = best_by_seg[seg]
        rows.append({
            "group": group, "model": model, "dataset": dataset,
            "segment": seg, "segment_label": "General" if seg == "general" else seg_json_labels.get(seg, seg),
            "n_users": n_users_by_seg[seg], "n_seeds": best_n,
            "best_config": best_config, f"mean_{metric}": best_mean, f"std_{metric}": best_std,
            "jt_config": general_best_config, "jt_stat": jt_stat, "jt_z": jt_z, "jt_p": jt_p,
            "jt_significant": jt_significant,
        })
    return rows


def _table_tex(rows: list, dataset: str, metric: str, seg_order: list, alpha: float) -> str:
    slug = metric.replace("@", "at")
    by_group = {}
    for r in rows:
        if r["dataset"] != dataset:
            continue
        by_group.setdefault(r["model"], []).append(r)
    lines = [
        r"% auto-generated by 04_build_segment_best_config_table.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Best hyperparameter configuration per user segment, %s (%s): "
        r"mean $\pm$ std of test %s across the 10 model seeds. $p_{trend}$: "
        r"one-sided Jonckheere-Terpstra test, applied to the General "
        r"(unsegmented) best config's own per-seed scores split by segment, "
        r"for the ordered alternative Blockbuster-focused $>$ Diverse $>$ "
        r"Niche; $^*$ marks $p_{trend} < %.2f$.}"
        % (_stylize_dataset(dataset), dataset, metric, alpha),
        r"\label{tab:segment_best_config_%s_%s}" % (slug, dataset),
        r"\small",
        r"\begin{tabular}{@{}llllrl@{}}",
        r"\toprule",
        r"Model & Segment & Config & Mean $\pm$ std & $n$ users & $p_{trend}$\\",
        r"\midrule",
    ]
    for model, model_rows in by_group.items():
        by_seg = {r["segment"]: r for r in model_rows}
        first = True
        jt_p = model_rows[0]["jt_p"]
        jt_sig = model_rows[0]["jt_significant"]
        jt_str = "n/a" if jt_p != jt_p else f"{jt_p:.2e}" + ("$^*$" if jt_sig else "")
        for seg in seg_order:
            r = by_seg.get(seg)
            if r is None:
                continue
            model_cell = model if first else ""
            trend_cell = jt_str if first else ""
            first = False
            cfg = r["best_config"] or "n/a"
            mean_v = r[f"mean_{metric}"]
            std_v = r[f"std_{metric}"]
            val = f"{mean_v:.4f} $\\pm$ {std_v:.4f}" if mean_v == mean_v else "n/a"
            lines.append(f"{model_cell} & {r['segment_label']} & {cfg} & {val} & "
                        f"{r['n_users']:,} & {trend_cell}" + r"\\")
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    alpha = cfg.thresholds.get("alpha", 0.05)
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"04_build_segment_best_config_table.py: segments empty in {cfg.config_path}")
    if seg_slugs != ["niche", "diverse", "blockbuster_focused"]:
        # _jonckheere_terpstra's one-sided alternative (Niche < Diverse <
        # Blockbuster-focused, see its docstring) is built directly from this
        # order -- config.yaml's segments: block happening to list them in
        # that order today is not itself enforced anywhere else, so a future
        # reordering (e.g. alphabetizing the YAML) would silently test a
        # different, mislabeled alternative with no error.
        raise SystemExit(
            "04_build_segment_best_config_table.py: config.yaml's segments: block must be "
            "ordered niche, diverse, blockbuster_focused for the Jonckheere-Terpstra ordered "
            f"alternative to mean what its caption claims -- got {seg_slugs}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"04_build_segment_best_config_table.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_best_config")
    csv_path = out_dir / "segment_best_config.csv"
    datasets = list(dict.fromkeys(d for (_m, d, _p) in groups))
    tex_paths = [out_dir / f"segment_best_config_{dataset}.tex" for dataset in datasets]
    index_path = out_dir / "segment_best_config_all.tex"
    if skip.already_done(csv_path, *tex_paths, index_path, force=args.force):
        print(f"04_build_segment_best_config_table.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["pandas", "scipy"], cfg)  # scipy: Jonckheere-Terpstra's normal-approx p-value

    payloads = [(cfg.paths["results_dir"], cfg.paths["user_groups_dir"], model, dataset, protocol,
                metric, seg_slugs, segments, alpha)
               for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="04_build_segment_best_config_table.py: per-group raw-metrics scan")
    all_rows = [r for group_rows in results for r in group_rows]
    if not all_rows:
        raise SystemExit("04_build_segment_best_config_table.py: no rows produced -- check results_dir/user_groups_dir")

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {csv_path}")

    seg_order = seg_slugs + ["general"]
    written = []
    for dataset, tex_path in zip(datasets, tex_paths):
        tex_path.write_text(_table_tex(all_rows, dataset, metric, seg_order, alpha))
        written.append(tex_path)
        print(f"wrote {tex_path}")

    index_path.write_text(
        "% auto-generated by 04_build_segment_best_config_table.py — do not edit\n"
        + "".join(r"\input{segment_best_config/%s}" % p.name + "\n" for p in written))
    print(f"wrote {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
