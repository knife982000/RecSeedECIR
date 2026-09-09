#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/06_build_segment_crossregret_test.py — does the
"same-seed selection generalizes better than cross-seed selection" effect RQ1's
crossregret_test.py already demonstrated for the unsegmented population (`cross_test/summary.csv`)
land harder on some user segments than others?

RQ1's diagonal-vs-off-diagonal test asks: does picking a hyperparameter config via seed t's own
validation ranking generalize to seed t's own test split better than a config picked via a
DIFFERENT seed s's validation ranking? This script asks the same question, but restricted to
each of the Niche/Diverse/Blockbuster-focused user segments (plus "General", every evaluated
user, matching RQ1's own unsegmented result as a baseline) separately -- so instead of one
population-level answer, it produces one per segment, and the four rank-biserial effect sizes can
be compared directly to see WHICH set of users pays the biggest generalization penalty from
cross-seed model selection.

Deliberately does NOT reselect a different "best config" per segment: the config chosen at each
selection seed is the SAME one 04_build_segment_best_config_table.py's own "General" row and
RQ1's own crossregret_test.py use -- the config a practitioner validating on the whole population
would actually deploy (read directly from analysis/{group}/cross_regret_{slug}.csv's
`chosen_config` column, already computed by analyze.py's analysis_cross_regret; NOT recomputed
here). What IS recomputed, fresh from results/{group}/{config}/metrics_{config}_seed_*.csv (test
split only, the same file 04 reads), is that chosen config's own mean test score restricted to
each segment's users, for every (config, seed) pair -- 04's own per-group computation pools this
across seeds to find each segment's single best config, discarding the per-seed detail; this
script needs that per-seed detail to build the same NxN selection-seed x eval-seed regret matrix
crossregret_test.py builds for the general population, once per segment.

Per (group, segment): oracle_segment(eval_seed) = max over ALL configs (not just the chosen one)
of that config's segment-restricted mean test score at eval_seed; regret(sel_seed, eval_seed) =
oracle_segment(eval_seed) - segment-restricted score of chosen_config[sel_seed] at eval_seed.
diag(t) = regret(t, t); offdiag_mean(t) = mean over s!=t of regret(s, t); paired_diff(t) =
offdiag_mean(t) - diag(t). One-sided paired Wilcoxon (H: median diff > 0, i.e. same-seed
generalizes better) + rank-biserial effect size, matched by eval seed t -- identical statistical
machinery to RQ1's crossregret_test.py (common/divergence_stats.py's wilcoxon_greater /
wilcoxon_rank_biserial, themselves mirroring divergence_analysis.py's originals), just re-run once
per segment instead of once for the whole population. Both absolute (metric points) and relative
(%) regret are computed side by side, the same "always pair the two" convention
segment_regret/segment_regret_abs already follow elsewhere in rq3_distribution -- relative regret
can swing wildly on Amazon's near-zero oracle scores, exactly as documented in
RESULTS_ANALYSIS.md's RQ1/RQ3 cross-cutting synthesis.

Per-group p-values are Holm-corrected within each segment's own 12-group family (4 separate Holm
families, one per segment -- not one shared 48-test family), matching the "one Holm family per
category" convention divergence_analysis.py's H3 (mean/max/median) already uses. A POOLED row per
segment concatenates the raw per-eval-seed diag/offdiag/diff values across all 12 groups (n up to
120) and reruns the same test once, matching crossregret_test.py's own pooling convention -- since
most individual (group, segment) cells are underpowered at n=10 (RQ1's own unsegmented test only
reached per-group significance in 4/12 groups), the POOLED-per-segment rows are the primary
evidence for "which segment is most affected," not the per-group grid.

Output:
  segment_crossregret.csv          long: one row per (group, segment): n_seeds, mean_diag_abs,
                                    mean_offdiag_abs, mean_diff_abs, rank_biserial_abs, p_abs,
                                    p_abs_holm, significant_abs, and the same six columns again
                                    with an _rel_pct suffix for relative regret
  segment_crossregret_pooled.csv   one row per segment: POOLED (n up to 120) same-vs-cross-seed
                                    test, same columns minus the holm ones -- the headline
                                    "which segment is most affected" comparison
  segment_crossregret_per_seed.csv long: one row per (group, segment, eval_seed): diag_abs,
                                    offdiag_abs, diag_rel_pct, offdiag_rel_pct -- the raw values
                                    segment_crossregret.csv's means are computed from, kept for
                                    07_build_segment_crossregret_figure.py's error
                                    bars/scatter (not needed by any CSV/tex output above, which
                                    only ever use the means)
  segment_crossregret_wide.csv     one row per group: {segment}_same_seed_abs /
                                    {segment}_cross_seed_abs for General/Blockbuster-focused/
                                    Diverse/Niche -- the quick-look table layout (absolute regret
                                    only; see segment_crossregret.csv for relative)
  segment_crossregret_pooled.tex   condensed LaTeX table of the pooled-per-segment headline row

Usage:
    python3 06_build_segment_crossregret_test.py
    python3 06_build_segment_crossregret_test.py --config ../../config_test.yaml   # 1 group, quick
    python3 06_build_segment_crossregret_test.py --force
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
from common import divergence_stats as dstats                  # noqa: E402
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
    """Test-split metrics only (`metrics_{config}_seed_*.csv`) -- the sibling
    `metrics_val_{config}_seed_*.csv` files never match this glob."""
    seeds = {}
    for f in sorted(config_dir.glob(f"metrics_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def _load_chosen_configs(analysis_dir: Path, group: str, slug: str) -> dict:
    """selection_seed -> chosen_config, read from analysis/{group}/cross_regret_{slug}.csv
    (already computed by analyze.py's analysis_cross_regret against the GENERAL population's
    own validation ranking) -- not reselected here, see module docstring."""
    import pandas as pd
    path = analysis_dir / group / f"cross_regret_{slug}.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["selection_seed", "chosen_config"],
                     dtype={"chosen_config": str})
    out = {}
    for sel, sub in df.groupby("selection_seed"):
        out[int(sel)] = sub["chosen_config"].iloc[0]  # constant across eval_seed by construction
    return out


def _segment_of_user(user_groups_dir: Path, dataset: str, protocol: str,
                     seg_json_labels: dict) -> dict:
    ug_path = user_groups_dir / f"{dataset}_{protocol}.json"
    if not ug_path.exists():
        return {}
    users = json.load(open(ug_path))["users"]
    label_to_slug = {v: k for k, v in seg_json_labels.items()}
    return {uid: label_to_slug.get(rec["group"]) for uid, rec in users.items()}


def _process_group(payload: tuple) -> tuple:
    (results_dir, analysis_dir, user_groups_dir, model, dataset, protocol, metric,
     seg_slugs, seg_json_labels, min_n) = payload
    import pandas as pd

    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    segs = seg_slugs + ["general"]
    empty_raw = {seg: {"diag_abs": [], "offdiag_abs": [], "diff_abs": [],
                       "diag_rel": [], "offdiag_rel": [], "diff_rel": []} for seg in segs}
    if not gdir.is_dir():
        return [], empty_raw, []

    slug = metric.replace("@", "at")
    chosen = _load_chosen_configs(analysis_dir, group, slug)
    if not chosen:
        return [], empty_raw, []

    seg_of_user = _segment_of_user(user_groups_dir, dataset, protocol, seg_json_labels)
    configs = _discover_configs(gdir)
    if not configs:
        return [], empty_raw, []

    # seg_metric[seg][config][seed] = mean metric, restricted to that segment's users
    seg_metric = {seg: {} for seg in segs}
    all_seeds = set()
    for config in configs:
        cdir = gdir / config
        seed_files = _find_seed_files(cdir, config)
        for seed, f in seed_files.items():
            df = pd.read_csv(f, dtype={"user_id": str}, usecols=["user_id", metric])
            all_seeds.add(seed)
            seg_metric["general"].setdefault(config, {})[seed] = float(df[metric].mean())
            if seg_of_user:
                df["_seg"] = df["user_id"].map(seg_of_user)
                for seg in seg_slugs:
                    sub = df[df["_seg"] == seg]
                    if len(sub):
                        seg_metric[seg].setdefault(config, {})[seed] = float(sub[metric].mean())
    all_seeds = sorted(all_seeds)

    rows, raw, per_seed_rows = [], {}, []
    for seg in segs:
        oracle = {}
        for t in all_seeds:
            vals = [seg_metric[seg][c][t] for c in seg_metric[seg] if t in seg_metric[seg][c]]
            if vals:
                oracle[t] = max(vals)

        diag_abs, offdiag_abs, diff_abs = [], [], []
        diag_rel, offdiag_rel, diff_rel = [], [], []
        for t in all_seeds:
            if t not in oracle or oracle[t] <= 0:
                continue
            per_sel_abs, per_sel_rel = {}, {}
            for s in all_seeds:
                if s not in chosen:
                    continue
                c = chosen[s]
                if c in seg_metric[seg] and t in seg_metric[seg][c]:
                    score = seg_metric[seg][c][t]
                    per_sel_abs[s] = oracle[t] - score
                    per_sel_rel[s] = 100.0 * (oracle[t] - score) / oracle[t]
            if t not in per_sel_abs:
                continue
            others_abs = [v for s, v in per_sel_abs.items() if s != t]
            others_rel = [v for s, v in per_sel_rel.items() if s != t]
            if not others_abs:
                continue
            d_abs, d_rel = per_sel_abs[t], per_sel_rel[t]
            om_abs = sum(others_abs) / len(others_abs)
            om_rel = sum(others_rel) / len(others_rel)
            diag_abs.append(d_abs); offdiag_abs.append(om_abs); diff_abs.append(om_abs - d_abs)
            diag_rel.append(d_rel); offdiag_rel.append(om_rel); diff_rel.append(om_rel - d_rel)
            per_seed_rows.append({
                "group": group, "model": model, "dataset": dataset, "segment": seg,
                "segment_label": "General" if seg == "general" else seg_json_labels.get(seg, seg),
                "eval_seed": t, "diag_abs": d_abs, "offdiag_abs": om_abs,
                "diag_rel_pct": d_rel, "offdiag_rel_pct": om_rel,
            })

        raw[seg] = {"diag_abs": diag_abs, "offdiag_abs": offdiag_abs, "diff_abs": diff_abs,
                   "diag_rel": diag_rel, "offdiag_rel": offdiag_rel, "diff_rel": diff_rel}

        p_abs = dstats.wilcoxon_greater(diff_abs, min_n)
        rb_abs = dstats.wilcoxon_rank_biserial(diff_abs, min_n)
        p_rel = dstats.wilcoxon_greater(diff_rel, min_n)
        rb_rel = dstats.wilcoxon_rank_biserial(diff_rel, min_n)

        rows.append({
            "group": group, "model": model, "dataset": dataset, "segment": seg,
            "segment_label": "General" if seg == "general" else seg_json_labels.get(seg, seg),
            "n_seeds": len(diff_abs),
            "mean_diag_abs": (sum(diag_abs) / len(diag_abs)) if diag_abs else float("nan"),
            "mean_offdiag_abs": (sum(offdiag_abs) / len(offdiag_abs)) if offdiag_abs else float("nan"),
            "mean_diff_abs": (sum(diff_abs) / len(diff_abs)) if diff_abs else float("nan"),
            "rank_biserial_abs": rb_abs, "p_abs": p_abs,
            "mean_diag_rel_pct": (sum(diag_rel) / len(diag_rel)) if diag_rel else float("nan"),
            "mean_offdiag_rel_pct": (sum(offdiag_rel) / len(offdiag_rel)) if offdiag_rel else float("nan"),
            "mean_diff_rel_pct": (sum(diff_rel) / len(diff_rel)) if diff_rel else float("nan"),
            "rank_biserial_rel_pct": rb_rel, "p_rel_pct": p_rel,
        })
    return rows, raw, per_seed_rows


def _table_tex(pooled_rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 06_build_segment_crossregret_test.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Same-seed vs. cross-seed oracle regret (absolute, pooled across all 12 "
        r"groups), per user segment. Same-seed: config selected via seed $t$'s own validation "
        r"ranking, evaluated on seed $t$'s test split. Cross-seed: mean over configs selected "
        r"via a different seed $s\neq t$'s validation ranking, evaluated on seed $t$'s test "
        r"split. One-sided paired Wilcoxon (cross $>$ same), matched by eval seed. "
        r"$^*$ marks $p < %.2f$.}" % alpha,
        r"\label{tab:segment_crossregret_pooled}",
        r"\small",
        r"\begin{tabular}{@{}lrrrrl@{}}",
        r"\toprule",
        r"Segment & $n$ & Same-seed & Cross-seed & rank-biserial & $p$\\",
        r"\midrule",
    ]
    for r in pooled_rows:
        p = r["p_abs"]
        sig = bool(p == p and p < alpha)
        p_str = "n/a" if p != p else f"{p:.2e}" + ("$^*$" if sig else "")
        lines.append(f"{r['segment_label']} & {r['n_seeds']} & {r['mean_diag_abs']:.5f} & "
                    f"{r['mean_offdiag_abs']:.5f} & {r['rank_biserial_abs']:+.3f} & "
                    f"{p_str}" + r"\\")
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
    min_n = cfg.thresholds.get("min_n", 10)
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"06_build_segment_crossregret_test.py: segments empty in {cfg.config_path}")

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"06_build_segment_crossregret_test.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_crossregret")
    csv_path = out_dir / "segment_crossregret.csv"
    pooled_path = out_dir / "segment_crossregret_pooled.csv"
    wide_path = out_dir / "segment_crossregret_wide.csv"
    tex_path = out_dir / "segment_crossregret_pooled.tex"
    per_seed_path = out_dir / "segment_crossregret_per_seed.csv"
    if skip.already_done(csv_path, pooled_path, wide_path, tex_path, per_seed_path,
                         force=args.force):
        print(f"06_build_segment_crossregret_test.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["pandas", "numpy", "scipy"], cfg)

    payloads = [(cfg.paths["results_dir"], cfg.paths["analysis_dir"], cfg.paths["user_groups_dir"],
                model, dataset, protocol, metric, seg_slugs, segments, min_n)
               for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="06_build_segment_crossregret_test.py: per-group raw-metrics scan")

    all_rows = [r for rows, _, _ in results for r in rows]
    if not all_rows:
        raise SystemExit("06_build_segment_crossregret_test.py: no rows produced -- check "
                          "results_dir/analysis_dir/user_groups_dir")

    all_per_seed_rows = [r for _, _, per_seed in results for r in per_seed]

    segs_order = seg_slugs + ["general"]
    for seg in segs_order:
        idxs = [i for i, r in enumerate(all_rows) if r["segment"] == seg]
        p_abs_holm = dstats.holm([all_rows[i]["p_abs"] for i in idxs])
        p_rel_holm = dstats.holm([all_rows[i]["p_rel_pct"] for i in idxs])
        for j, i in enumerate(idxs):
            pa, pr = p_abs_holm[j], p_rel_holm[j]
            all_rows[i]["p_abs_holm"] = pa
            all_rows[i]["p_rel_pct_holm"] = pr
            all_rows[i]["significant_abs"] = bool(pa == pa and pa < alpha)
            all_rows[i]["significant_rel_pct"] = bool(pr == pr and pr < alpha)

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["group", "model", "dataset", "segment", "segment_label", "n_seeds",
                 "mean_diag_abs", "mean_offdiag_abs", "mean_diff_abs", "rank_biserial_abs",
                 "p_abs", "p_abs_holm", "significant_abs",
                 "mean_diag_rel_pct", "mean_offdiag_rel_pct", "mean_diff_rel_pct",
                 "rank_biserial_rel_pct", "p_rel_pct", "p_rel_pct_holm", "significant_rel_pct"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k) for k in fieldnames})
    print(f"wrote {csv_path}")

    per_seed_fieldnames = ["group", "model", "dataset", "segment", "segment_label", "eval_seed",
                           "diag_abs", "offdiag_abs", "diag_rel_pct", "offdiag_rel_pct"]
    with open(per_seed_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_seed_fieldnames)
        w.writeheader()
        w.writerows(all_per_seed_rows)
    print(f"wrote {per_seed_path}")

    # ---- pooled per segment (concatenate raw diag/offdiag/diff across all 12 groups) ----
    pooled_rows = []
    for seg in segs_order:
        raw = {"diag_abs": [], "offdiag_abs": [], "diff_abs": [],
              "diag_rel": [], "offdiag_rel": [], "diff_rel": []}
        for _, group_raw, _ in results:
            for k in raw:
                raw[k].extend(group_raw[seg][k])
        p_abs = dstats.wilcoxon_greater(raw["diff_abs"], min_n)
        rb_abs = dstats.wilcoxon_rank_biserial(raw["diff_abs"], min_n)
        p_rel = dstats.wilcoxon_greater(raw["diff_rel"], min_n)
        rb_rel = dstats.wilcoxon_rank_biserial(raw["diff_rel"], min_n)
        pooled_rows.append({
            "segment": seg, "segment_label": "General" if seg == "general" else segments.get(seg, seg),
            "n_seeds": len(raw["diff_abs"]),
            "mean_diag_abs": (sum(raw["diag_abs"]) / len(raw["diag_abs"])) if raw["diag_abs"] else float("nan"),
            "mean_offdiag_abs": (sum(raw["offdiag_abs"]) / len(raw["offdiag_abs"])) if raw["offdiag_abs"] else float("nan"),
            "mean_diff_abs": (sum(raw["diff_abs"]) / len(raw["diff_abs"])) if raw["diff_abs"] else float("nan"),
            "rank_biserial_abs": rb_abs, "p_abs": p_abs,
            "significant_abs": bool(p_abs == p_abs and p_abs < alpha),
            "mean_diag_rel_pct": (sum(raw["diag_rel"]) / len(raw["diag_rel"])) if raw["diag_rel"] else float("nan"),
            "mean_offdiag_rel_pct": (sum(raw["offdiag_rel"]) / len(raw["offdiag_rel"])) if raw["offdiag_rel"] else float("nan"),
            "mean_diff_rel_pct": (sum(raw["diff_rel"]) / len(raw["diff_rel"])) if raw["diff_rel"] else float("nan"),
            "rank_biserial_rel_pct": rb_rel, "p_rel_pct": p_rel,
            "significant_rel_pct": bool(p_rel == p_rel and p_rel < alpha),
        })
    pooled_fieldnames = ["segment", "segment_label", "n_seeds",
                        "mean_diag_abs", "mean_offdiag_abs", "mean_diff_abs",
                        "rank_biserial_abs", "p_abs", "significant_abs",
                        "mean_diag_rel_pct", "mean_offdiag_rel_pct", "mean_diff_rel_pct",
                        "rank_biserial_rel_pct", "p_rel_pct", "significant_rel_pct"]
    with open(pooled_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pooled_fieldnames)
        w.writeheader()
        w.writerows(pooled_rows)
    print(f"wrote {pooled_path}")

    # ---- wide quick-look table: one row per group ----
    display_segs = [s for s in ["general", "blockbuster_focused", "diverse", "niche"]
                    if s in segs_order]
    by_group = {}
    for r in all_rows:
        by_group.setdefault(r["group"], {"group": r["group"], "model": r["model"],
                                        "dataset": r["dataset"]})[r["segment"]] = r
    wide_fieldnames = ["group", "model", "dataset"]
    for seg in display_segs:
        wide_fieldnames += [f"{seg}_same_seed_abs", f"{seg}_cross_seed_abs"]
    wide_rows = []
    for group, cell in sorted(by_group.items()):
        row = {"group": cell["group"], "model": cell["model"], "dataset": cell["dataset"]}
        for seg in display_segs:
            r = cell.get(seg)
            row[f"{seg}_same_seed_abs"] = r["mean_diag_abs"] if r else float("nan")
            row[f"{seg}_cross_seed_abs"] = r["mean_offdiag_abs"] if r else float("nan")
        wide_rows.append(row)
    with open(wide_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=wide_fieldnames)
        w.writeheader()
        w.writerows(wide_rows)
    print(f"wrote {wide_path}")

    ordered_pooled = [next(r for r in pooled_rows if r["segment"] == s) for s in display_segs]
    tex_path.write_text(_table_tex(ordered_pooled, alpha))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
