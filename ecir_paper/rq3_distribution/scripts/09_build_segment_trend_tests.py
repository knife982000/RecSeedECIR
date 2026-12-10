#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/09_build_segment_trend_tests.py — three ordered-alternative
hypotheses about the Niche/Diverse/Blockbuster-focused segments, each tested two ways: an omnibus
3-way trend test AND the three pairwise sub-comparisons it's built from.

Hypotheses (all one-sided, all "does segment X differ from segment Y in the stated direction"):
  H1 val->test regret (lower is worse):        Blockbuster-focused < Diverse < Niche
  H2 cross-seed Jaccard@k stability (higher is more stable): Blockbuster-focused > Diverse > Niche
  H3 cross-seed AO@k stability (higher is more stable):      Blockbuster-focused > Diverse > Niche

Paired/blocked design -- this is the point of the whole script, not an implementation detail: each
row is (model, dataset, seed1, seed2, niche_value, diverse_value, blockbuster_focused_value), and a
comparison is only ever meaningful ROW BY ROW (same model, same dataset, same seed1, same seed2)
-- comparing e.g. (BPR, ml-1m, 1, 2, niche) against (BPR, Amazon-All-Beauty, 1, 2, diverse) or
against (BPR, ml-1m, 1, 1, niche) would mix unrelated units. This is why the omnibus test is
Page's L trend test (the matched/blocked analog of Jonckheere-Terpstra -- same relationship as
Friedman is to Kruskal-Wallis) rather than an unpaired test, and why the sub-comparisons are
ONE-SIDED PAIRED WILCOXON SIGNED-RANK tests on the row-wise difference, not unpaired tests.

Why the omnibus test alone is not enough: Page's L is a joint rank-weighted statistic across all
three columns, so it can come back significant even when one of the three pairwise sub-orderings
is individually reversed -- e.g. an earlier draft of H1 (restricted to seed1 != seed2, "cross"
regret only) found a significant omnibus result for Blockbuster < Diverse < Niche, but the
Blockbuster-vs-Diverse sub-comparison was actually reversed in 62.5% of rows (Diverse's mean was
LOWER than Blockbuster-focused's in every one of the 3 datasets) -- the omnibus significance was
being carried entirely by Niche being reliably worst, not by the full 3-way order holding. Reporting
only the omnibus number would have been misleading. Both numbers are reported here; the pairwise
breakdown is the one that should drive any claim about a specific segment pair.

Why seed1/seed2 inclusion differs between H1 and H2/H3:
  H1 (regret): seed1=selection_seed, seed2=eval_seed, ALL 10x10=100 combinations per group,
  INCLUDING seed1==seed2 (same-seed regret is a real part of "val->test regret" for this
  hypothesis -- unlike an earlier draft that restricted to cross-seed pairs only).
  H2/H3 (Jaccard/AO): seed1<seed2 only, 45 of the 90 possible ordered pairs per group. Both
  Jaccard@k and Average Overlap@k are SYMMETRIC functions of the unordered seed pair
  (sim(list_a, list_b) == sim(list_b, list_a) by construction, since both are built purely from
  intersection sizes) -- computing both (s1,s2) and (s2,s1) would produce two rows with IDENTICAL
  values, which is pseudo-replication (fake extra data), not new information, and would silently
  shrink the reported p-values without adding real evidence.

H1's chosen-config-per-seed comes from analysis/{group}/cross_regret_{slug}.csv's `chosen_config`
column (already computed by analyze.py's analysis_cross_regret against the GENERAL population's
own validation ranking -- not reselected here), the same source
06_build_segment_crossregret_test.py uses; H1's own per-segment oracle/score computation is fresh
from raw results/{group}/{config}/metrics_{config}_seed_*.csv, also matching 06's approach. H2/H3
are fresh from raw results/{group}/{config}/recs_*.csv (common/divergence_io.py), computing
Jaccard@k and Average Overlap@k (the exact `average_overlap` definition sim_analysis.py uses:
(1/k) * sum_{i=1..k} |prefix_i(a) ∩ prefix_i(b)| / i) together in one pass per user (they share the
same per-seed-pair, per-user list loading, so computing both at once roughly halves the wall time
versus two separate scans) -- pooled across a group's configs by per-pair averaging, the same
"pool across configs" convention H6/H8/H9 already use.

Output:
  h1_regret_paired.csv       long: model, dataset, seed1, seed2, niche, diverse,
                              blockbuster_focused -- the paired val->test regret dataset (up to
                              100 rows/group)
  h2_jaccard_paired.csv      same shape, Jaccard@k stability (up to 45 rows/group)
  h3_ao_paired.csv           same shape, Average Overlap@k stability (up to 45 rows/group)
  segment_trend_summary.csv  one row per hypothesis: n_rows, page_L, p_omnibus, p_omnibus_holm
                              (Holm-corrected across these 3 omnibus tests), significant_omnibus
  segment_trend_pairwise.csv one row per (hypothesis, sub_hypothesis) -- 3 hypotheses x 3 pairs =
                              9 rows: n_rows, median_diff, rank_biserial, p_wilcoxon,
                              p_wilcoxon_holm (Holm-corrected within each hypothesis's own 3-pair
                              family, NOT across all 9), significant -- this is the primary
                              evidence, see module docstring
  segment_trend_summary.tex  condensed LaTeX table, omnibus + pairwise rows

Usage:
    python3 09_build_segment_trend_tests.py
    python3 09_build_segment_trend_tests.py --config ../../config_test.yaml   # 1 group, quick
    python3 09_build_segment_trend_tests.py --force
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import divergence_io as dio                        # noqa: E402
from common import divergence_stats as dstats                  # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


# ---------------------------------------------------------------------------
# H1 -- val->test regret, row = (model, dataset, selection_seed, eval_seed), ALL pairs
# ---------------------------------------------------------------------------

def _discover_configs_metrics(group_dir: Path) -> list:
    return sorted(d.name for d in group_dir.iterdir()
                 if d.is_dir() and any(d.glob("metrics_*_seed_*.csv")))


def _find_metrics_seed_files(config_dir: Path, config: str) -> dict:
    seeds = {}
    for f in sorted(config_dir.glob(f"metrics_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def _load_chosen_configs(analysis_dir: Path, group: str, slug: str) -> dict:
    import pandas as pd
    path = analysis_dir / group / f"cross_regret_{slug}.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["selection_seed", "chosen_config"],
                     dtype={"chosen_config": str})
    out = {}
    for sel, sub in df.groupby("selection_seed"):
        out[int(sel)] = sub["chosen_config"].iloc[0]
    return out


def _segment_of_user(user_groups_dir: Path, dataset: str, protocol: str,
                     seg_json_labels: dict) -> dict:
    ug_path = user_groups_dir / f"{dataset}_{protocol}.json"
    if not ug_path.exists():
        return {}
    users = json.load(open(ug_path))["users"]
    label_to_slug = {v: k for k, v in seg_json_labels.items()}
    return {uid: label_to_slug.get(rec["group"]) for uid, rec in users.items()}


def _h1_process_group(payload: tuple) -> list:
    (results_dir, analysis_dir, user_groups_dir, model, dataset, protocol, metric,
     seg_slugs, seg_json_labels) = payload
    import pandas as pd

    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    rows = []
    if not gdir.is_dir():
        return rows

    slug = metric.replace("@", "at")
    chosen = _load_chosen_configs(analysis_dir, group, slug)
    if not chosen:
        return rows
    seg_of_user = _segment_of_user(user_groups_dir, dataset, protocol, seg_json_labels)
    configs = _discover_configs_metrics(gdir)
    if not configs:
        return rows

    seg_metric = {seg: {} for seg in seg_slugs}
    all_seeds = set()
    for config in configs:
        cdir = gdir / config
        for seed, f in _find_metrics_seed_files(cdir, config).items():
            df = pd.read_csv(f, dtype={"user_id": str}, usecols=["user_id", metric])
            all_seeds.add(seed)
            if seg_of_user:
                df["_seg"] = df["user_id"].map(seg_of_user)
                for seg in seg_slugs:
                    sub = df[df["_seg"] == seg]
                    if len(sub):
                        seg_metric[seg].setdefault(config, {})[seed] = float(sub[metric].mean())
    all_seeds = sorted(all_seeds)

    oracle = {seg: {} for seg in seg_slugs}
    for seg in seg_slugs:
        for t in all_seeds:
            vals = [seg_metric[seg][c][t] for c in seg_metric[seg] if t in seg_metric[seg][c]]
            if vals:
                oracle[seg][t] = max(vals)

    cell = {seg: {} for seg in seg_slugs}
    for seg in seg_slugs:
        for t in all_seeds:
            o = oracle[seg].get(t)
            if not o or o <= 0:
                continue
            for s in all_seeds:
                if s not in chosen:
                    continue
                c = chosen[s]
                if c in seg_metric[seg] and t in seg_metric[seg][c]:
                    score = seg_metric[seg][c][t]
                    cell[seg][(s, t)] = 100.0 * (o - score) / o

    for s in all_seeds:
        for t in all_seeds:  # includes s == t: same-seed regret is part of this hypothesis
            vals = [cell[seg].get((s, t)) for seg in seg_slugs]
            if all(v is not None for v in vals):
                rows.append({"model": model, "dataset": dataset, "seed1": s, "seed2": t,
                           **{seg: v for seg, v in zip(seg_slugs, vals)}})
    return rows


# ---------------------------------------------------------------------------
# H2/H3 -- jaccard + AO@k stability, row = (model, dataset, seed1<seed2)
# ---------------------------------------------------------------------------

def _average_overlap_from_prefix_sets(pa: list, pb: list, k: int) -> float:
    total = 0.0
    for i in range(k):
        total += len(pa[i] & pb[i]) / (i + 1)
    return total / k


def _h23_process_group(payload: tuple) -> tuple:
    (results_dir, user_groups_dir, model, dataset, protocol, seg_slugs, seg_json_labels, k) = payload

    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    if not gdir.is_dir():
        return [], []

    seg_of_user = _segment_of_user(user_groups_dir, dataset, protocol, seg_json_labels)
    configs = dio.discover_configs(gdir)
    if not configs:
        return [], []

    jacc_acc: dict = defaultdict(list)
    ao_acc: dict = defaultdict(list)

    for config in configs:
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}
        seeds = sorted(seed_recs)
        common = dio.common_users(seed_recs)
        users_by_seg = defaultdict(list)
        for u in common:
            seg = seg_of_user.get(u)
            if seg in seg_slugs:
                users_by_seg[seg].append(u)

        full_sets: dict = {s: {} for s in seeds}
        prefix_sets: dict = {s: {} for s in seeds}
        for s in seeds:
            recs = seed_recs[s]
            for u in common:
                lst = recs[u][:k]
                full_sets[s][u] = set(lst)
                ps, cur = [], set()
                for it in lst:
                    cur = cur | {it}
                    ps.append(cur)
                while len(ps) < k:
                    ps.append(ps[-1] if ps else set())
                prefix_sets[s][u] = ps

        pairs = list(itertools.combinations(seeds, 2))
        for seg in seg_slugs:
            us = users_by_seg.get(seg, [])
            if not us:
                continue
            for s1, s2 in pairs:
                jvals, avals = [], []
                fs1, fs2 = full_sets[s1], full_sets[s2]
                ps1, ps2 = prefix_sets[s1], prefix_sets[s2]
                for u in us:
                    a, b = fs1[u], fs2[u]
                    jvals.append(len(a & b) / len(a | b) if (a or b) else 1.0)
                    avals.append(_average_overlap_from_prefix_sets(ps1[u], ps2[u], k))
                jacc_acc[(s1, s2, seg)].append(sum(jvals) / len(jvals))
                ao_acc[(s1, s2, seg)].append(sum(avals) / len(avals))
        del seed_recs, full_sets, prefix_sets

    jacc_rows, ao_rows = [], []
    all_pairs = sorted({(s1_, s2_) for (s1_, s2_, _seg) in jacc_acc})
    for s1, s2 in all_pairs:
        jvals = {seg: jacc_acc.get((s1, s2, seg)) for seg in seg_slugs}
        avals = {seg: ao_acc.get((s1, s2, seg)) for seg in seg_slugs}
        if all(jvals[seg] for seg in seg_slugs):
            jacc_rows.append({"model": model, "dataset": dataset, "seed1": s1, "seed2": s2,
                             **{seg: sum(jvals[seg]) / len(jvals[seg]) for seg in seg_slugs}})
        if all(avals[seg] for seg in seg_slugs):
            ao_rows.append({"model": model, "dataset": dataset, "seed1": s1, "seed2": s2,
                           **{seg: sum(avals[seg]) / len(avals[seg]) for seg in seg_slugs}})
    return jacc_rows, ao_rows


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def _page_trend(rows: list, order: list) -> tuple:
    import numpy as np
    from scipy.stats import page_trend_test
    if len(rows) < 3:
        return float("nan"), float("nan")
    data = np.asarray([[float(r[c]) for c in order] for r in rows], dtype=float)
    res = page_trend_test(data, method="asymptotic")
    return float(res.statistic), float(res.pvalue)


def _pairwise_wilcoxon(rows: list, greater_col: str, lesser_col: str, min_n: int) -> tuple:
    """H1: median(greater_col - lesser_col) > 0, i.e. greater_col > lesser_col, row-paired."""
    import numpy as np
    diffs = [float(r[greater_col]) - float(r[lesser_col]) for r in rows]
    p = dstats.wilcoxon_greater(diffs, min_n)
    rb = dstats.wilcoxon_rank_biserial(diffs, min_n)
    median_diff = float(np.median(diffs)) if diffs else float("nan")
    return len(diffs), median_diff, rb, p


def _table_tex(omnibus_rows: list, pairwise_rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 09_build_segment_trend_tests.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Segment trend tests: omnibus Page's $L$ (3-way ordered alternative) and the "
        r"three pairwise one-sided paired Wilcoxon sub-comparisons it is built from, Holm-corrected "
        r"within each hypothesis's own family. $^*$ marks $p < %.2f$.}" % alpha,
        r"\label{tab:segment_trend_tests}",
        r"\small",
        r"\begin{tabular}{@{}llrrl@{}}",
        r"\toprule",
        r"Hypothesis & Comparison & $n$ & statistic & $p$ (Holm)\\",
        r"\midrule",
    ]
    for orow in omnibus_rows:
        p = orow["p_omnibus_holm"]
        sig = orow["significant_omnibus"]
        p_str = "n/a" if p != p else f"{p:.2e}" + ("$^*$" if sig else "")
        lines.append(f"{orow['hypothesis']} & omnibus (Page $L$) & {orow['n_rows']} & "
                    f"{orow['page_L']:.1f} & {p_str}" + r"\\")
        for prow in pairwise_rows:
            if prow["hypothesis"] != orow["hypothesis"]:
                continue
            pp = prow["p_wilcoxon_holm"]
            psig = prow["significant"]
            pp_str = "n/a" if pp != pp else f"{pp:.2e}" + ("$^*$" if psig else "")
            lines.append(f" & {prow['sub_hypothesis']} & {prow['n_rows']} & "
                        f"rb={prow['rank_biserial']:+.3f} & {pp_str}" + r"\\")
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
    min_n = cfg.thresholds.get("min_n", 10)
    segments = cfg.segments
    seg_slugs = list(segments.keys())
    if not segments:
        raise SystemExit(f"09_build_segment_trend_tests.py: segments empty in {cfg.config_path}")
    k = cfg.k or 10

    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"09_build_segment_trend_tests.py: no groups found for coverage "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq3", "segment_trend_tests")
    h1_path = out_dir / "h1_regret_paired.csv"
    h2_path = out_dir / "h2_jaccard_paired.csv"
    h3_path = out_dir / "h3_ao_paired.csv"
    summary_path = out_dir / "segment_trend_summary.csv"
    pairwise_path = out_dir / "segment_trend_pairwise.csv"
    tex_path = out_dir / "segment_trend_summary.tex"
    if skip.already_done(h1_path, h2_path, h3_path, summary_path, pairwise_path, tex_path,
                         force=args.force):
        print(f"09_build_segment_trend_tests.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)
    import numpy as np  # noqa: F401 (ensures numpy import order matches pyenv.ensure dispatch)

    payloads1 = [(cfg.paths["results_dir"], cfg.paths["analysis_dir"], cfg.paths["user_groups_dir"],
                model, dataset, protocol, metric, seg_slugs, segments)
               for (model, dataset, protocol) in groups]
    results1 = parallel.run_parallel(_h1_process_group, payloads1, cfg, use_processes=True,
                                     desc="09_build_segment_trend_tests.py: H1 per-group raw-metrics scan")
    h1_rows = [r for rows in results1 for r in rows]

    payloads23 = [(cfg.paths["results_dir"], cfg.paths["user_groups_dir"],
                  model, dataset, protocol, seg_slugs, segments, k)
                 for (model, dataset, protocol) in groups]
    results23 = parallel.run_parallel(_h23_process_group, payloads23, cfg, use_processes=True,
                                      desc="09_build_segment_trend_tests.py: H2/H3 per-group raw-recs scan")
    h2_rows = [r for jrows, _arows in results23 for r in jrows]
    h3_rows = [r for _jrows, arows in results23 for r in arows]

    if not h1_rows or not h2_rows or not h3_rows:
        raise SystemExit("09_build_segment_trend_tests.py: one or more hypotheses produced no "
                          "rows -- check results_dir/analysis_dir/user_groups_dir")

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "dataset", "seed1", "seed2"] + seg_slugs
    for path, rows in [(h1_path, h1_rows), (h2_path, h2_rows), (h3_path, h3_rows)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")

    hyp_defs = [
        ("H1_regret_val_test", h1_rows, ["blockbuster_focused", "diverse", "niche"],
         "val->test regret (lower=better): Blockbuster-focused < Diverse < Niche"),
        ("H2_jaccard_stability", h2_rows, ["niche", "diverse", "blockbuster_focused"],
         "Jaccard@k stability (higher=better): Blockbuster-focused > Diverse > Niche"),
        ("H3_ao_stability", h3_rows, ["niche", "diverse", "blockbuster_focused"],
         "AO@k stability (higher=better): Blockbuster-focused > Diverse > Niche"),
    ]
    omnibus_rows, omnibus_p = [], []
    for name, rows, order, desc in hyp_defs:
        L, p = _page_trend(rows, order)
        omnibus_p.append(p)
        omnibus_rows.append({"hypothesis": name, "description": desc, "n_rows": len(rows),
                            "page_L": L, "p_omnibus": p})
    p_omnibus_holm = dstats.holm(omnibus_p)
    for row, ph in zip(omnibus_rows, p_omnibus_holm):
        row["p_omnibus_holm"] = ph
        row["significant_omnibus"] = bool(ph == ph and ph < alpha)

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["hypothesis", "description", "n_rows", "page_L",
                                          "p_omnibus", "p_omnibus_holm", "significant_omnibus"])
        w.writeheader()
        w.writerows(omnibus_rows)
    print(f"wrote {summary_path}")

    # pairwise sub-hypotheses: (greater_col, lesser_col, label), one Holm family per hypothesis
    pairwise_specs = {
        "H1_regret_val_test": [
            ("diverse", "blockbuster_focused", "Blockbuster-focused < Diverse"),
            ("niche", "diverse", "Diverse < Niche"),
            ("niche", "blockbuster_focused", "Blockbuster-focused < Niche"),
        ],
        "H2_jaccard_stability": [
            ("blockbuster_focused", "diverse", "Blockbuster-focused > Diverse"),
            ("diverse", "niche", "Diverse > Niche"),
            ("blockbuster_focused", "niche", "Blockbuster-focused > Niche"),
        ],
        "H3_ao_stability": [
            ("blockbuster_focused", "diverse", "Blockbuster-focused > Diverse"),
            ("diverse", "niche", "Diverse > Niche"),
            ("blockbuster_focused", "niche", "Blockbuster-focused > Niche"),
        ],
    }
    rows_by_hyp = {"H1_regret_val_test": h1_rows, "H2_jaccard_stability": h2_rows,
                  "H3_ao_stability": h3_rows}

    pairwise_rows = []
    for hyp_name, specs in pairwise_specs.items():
        rows = rows_by_hyp[hyp_name]
        meta, pvals = [], []
        for greater_col, lesser_col, label in specs:
            n, median_diff, rb, p = _pairwise_wilcoxon(rows, greater_col, lesser_col, min_n)
            meta.append((label, n, median_diff, rb))
            pvals.append(p)
        p_holm = dstats.holm(pvals)
        for (label, n, median_diff, rb), p, ph in zip(meta, pvals, p_holm):
            pairwise_rows.append({
                "hypothesis": hyp_name, "sub_hypothesis": label, "n_rows": n,
                "median_diff": median_diff, "rank_biserial": rb,
                "p_wilcoxon": p, "p_wilcoxon_holm": ph,
                "significant": bool(ph == ph and ph < alpha),
            })

    with open(pairwise_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["hypothesis", "sub_hypothesis", "n_rows", "median_diff",
                                          "rank_biserial", "p_wilcoxon", "p_wilcoxon_holm",
                                          "significant"])
        w.writeheader()
        w.writerows(pairwise_rows)
    print(f"wrote {pairwise_path}")

    tex_path.write_text(_table_tex(omnibus_rows, pairwise_rows, alpha))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
