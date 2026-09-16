#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/11_build_h10_activity_popularity_crosscheck.py — H10: two
paired sub-hypotheses about training profile size and item popularity, formalizing the
activity-vs-recommendation-popularity mechanism explored ad hoc alongside H9
(09_build_h9_user_itemset_stability.py) before this script existed.

**H10a (user side).** Users with longer training profiles receive recommendations of LESS
popular items on average -- one-sided Spearman (rho < 0) between a user's log10 training
activity and the mean log10 popularity of the items recommended to them across seeds.

**H10b (item side, mirror of H10a).** Less popular items have an audience of users with
LARGER training profiles on average -- one-sided Spearman (rho < 0) between an item's log10
popularity and the mean log10 activity of the users it is recommended to across seeds.

Both are computed fresh from results/{group}/{config}/recs_*.csv (common/divergence_io.py),
same as H8/H9 -- no precomputed CSV exists for either. Per config: every (seed, user, item)
occurrence in that config's top-k lists contributes one data point to BOTH a running per-user
mean (its item's log-popularity, for H10a) and a running per-item mean (its user's
log-activity, for H10b) -- computed in one pass per config since both read the same seed_recs.
Per-unit results are then pooled across a group's configs (mean-per-user / mean-per-item
across configs, same pooling H8/H9/H6 use, to avoid the pseudo-replication a naive
concatenate-then-test would introduce -- see H8's own docstring for why) before the one
group-level Spearman test per sub-hypothesis.

Groups are processed in parallel (common/parallel.py, one process per group), matching H8/H9's
own use_processes=True convention.

Output:
  h10_summary.csv            one row per group: n_users, h10a_rho, h10a_p, h10a_significant,
                              n_items, h10b_rho, h10b_p, h10b_significant
  h10_summary.tex             condensed LaTeX table, same rows, both sub-hypotheses side by side
  h10a_per_user/{group}.csv   user_id, mean_rec_log_popularity, log_activity -- the intermediate
                              per-user scatter data behind H10a, pooled across configs
  h10b_per_item/{group}.csv   item_id, mean_audience_log_activity, log_popularity -- same,
                              H10b's per-item scatter data

Usage:
    python3 11_build_h10_activity_popularity_crosscheck.py
    python3 11_build_h10_activity_popularity_crosscheck.py --config ../../config_test.yaml   # 1 group, quick
    python3 11_build_h10_activity_popularity_crosscheck.py --force
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import divergence_io as dio                        # noqa: E402
from common import divergence_stats as dstats                  # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


def _config_h10_stats(seed_recs: dict, k: int, popularity: dict, activity: dict) -> tuple:
    """One pass over this config's seed_recs, feeding both sub-hypotheses at once.
    Returns (user_mean_recpop, item_mean_audience_activity):
      user_mean_recpop[uid]        = mean log10(popularity) over every item recommended to
                                      uid across this config's seeds (H10a's per-config value)
      item_mean_audience_activity[item] = mean log10(activity) over every user item was
                                      recommended to across this config's seeds (H10b's)
    """
    user_sum: dict = {}
    user_cnt: dict = {}
    item_sum: dict = {}
    item_cnt: dict = {}
    for seed, recs in seed_recs.items():
        for uid, items in recs.items():
            act = activity.get(uid)
            la = math.log10(act) if act else None
            for item in items[:k]:
                pop = popularity.get(item)
                if pop:
                    user_sum[uid] = user_sum.get(uid, 0.0) + math.log10(pop)
                    user_cnt[uid] = user_cnt.get(uid, 0) + 1
                if la is not None:
                    item_sum[item] = item_sum.get(item, 0.0) + la
                    item_cnt[item] = item_cnt.get(item, 0) + 1

    user_mean = {u: user_sum[u] / user_cnt[u] for u in user_sum}
    item_mean = {i: item_sum[i] / item_cnt[i] for i in item_sum}
    return user_mean, item_mean


def _process_group(payload: tuple) -> tuple:
    results_dir, dataset_dir, model, dataset, protocol, k, alpha, min_n = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    summary_row = {
        "group": group, "model": model, "dataset": dataset,
        "n_users": 0, "h10a_rho": float("nan"), "h10a_p": float("nan"), "h10a_significant": False,
        "n_items": 0, "h10b_rho": float("nan"), "h10b_p": float("nan"), "h10b_significant": False,
    }
    if not gdir.is_dir():
        return summary_row, [], []

    popularity = dio.load_item_popularity(dataset_dir, dataset)
    activity = dio.load_user_activity(dataset_dir, dataset)

    pooled_user: dict = {}
    pooled_user_cnt: dict = {}
    pooled_item: dict = {}
    pooled_item_cnt: dict = {}
    for config in dio.discover_configs(gdir):
        cdir = gdir / config
        seed_files = dio.find_seed_files(cdir, config)
        if len(seed_files) < 2:
            continue
        seed_recs = {s: dio.load_recs(f, k) for s, f in seed_files.items()}
        user_mean, item_mean = _config_h10_stats(seed_recs, k, popularity, activity)
        for u, v in user_mean.items():
            pooled_user[u] = pooled_user.get(u, 0.0) + v
            pooled_user_cnt[u] = pooled_user_cnt.get(u, 0) + 1
        for i, v in item_mean.items():
            pooled_item[i] = pooled_item.get(i, 0.0) + v
            pooled_item_cnt[i] = pooled_item_cnt.get(i, 0) + 1
        del seed_recs

    # H10a: user activity vs. mean recommended-item popularity (expect rho < 0)
    per_user_rows, act_x, recpop_y = [], [], []
    for uid, s in pooled_user.items():
        act = activity.get(uid)
        if not act:
            continue
        mean_recpop = s / pooled_user_cnt[uid]
        la = math.log10(act)
        per_user_rows.append({"group": group, "model": model, "dataset": dataset,
                             "user_id": uid, "mean_rec_log_popularity": mean_recpop,
                             "log_activity": la})
        act_x.append(la)
        recpop_y.append(mean_recpop)

    summary_row["n_users"] = len(act_x)
    if len(act_x) >= min_n:
        rho, p = dstats.spearman_less(act_x, recpop_y)
        summary_row.update({"h10a_rho": rho, "h10a_p": p,
                            "h10a_significant": bool(p == p and p < alpha)})

    # H10b: item popularity vs. mean audience activity (expect rho < 0)
    per_item_rows, pop_x, aud_y = [], [], []
    for item, s in pooled_item.items():
        pop = popularity.get(item)
        if not pop:
            continue
        mean_audact = s / pooled_item_cnt[item]
        lp = math.log10(pop)
        per_item_rows.append({"group": group, "model": model, "dataset": dataset,
                             "item_id": item, "mean_audience_log_activity": mean_audact,
                             "log_popularity": lp})
        pop_x.append(lp)
        aud_y.append(mean_audact)

    summary_row["n_items"] = len(pop_x)
    if len(pop_x) >= min_n:
        rho, p = dstats.spearman_less(pop_x, aud_y)
        summary_row.update({"h10b_rho": rho, "h10b_p": p,
                            "h10b_significant": bool(p == p and p < alpha)})

    return summary_row, per_user_rows, per_item_rows


def _table_tex(rows: list, alpha: float) -> str:
    lines = [
        r"% auto-generated by 11_build_h10_activity_popularity_crosscheck.py — do not edit",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{H10: (a) user training activity vs. mean log$_{10}$ popularity of items "
        r"recommended to them, and (b) item log$_{10}$ popularity vs. mean training activity "
        r"of its recommendation audience -- both one-sided Spearman correlations expecting "
        r"$\rho < 0$, pooled across each group's configs. $^*$ marks $p < %.2f$.}"
        % alpha,
        r"\label{tab:h10_activity_popularity_crosscheck}",
        r"\small",
        r"\begin{tabular}{@{}llrlrl@{}}",
        r"\toprule",
        r"Model & Dataset & $n$ users & H10a $\rho$ ($p$) & $n$ items & H10b $\rho$ ($p$)\\",
        r"\midrule",
    ]
    for r in rows:
        a_p = "n/a" if r["h10a_p"] != r["h10a_p"] else f"{r['h10a_p']:.1e}" + ("$^*$" if r["h10a_significant"] else "")
        b_p = "n/a" if r["h10b_p"] != r["h10b_p"] else f"{r['h10b_p']:.1e}" + ("$^*$" if r["h10b_significant"] else "")
        lines.append(f"{r['model']} & {_stylize_dataset(r['dataset'])} & {r['n_users']} & "
                    f"{r['h10a_rho']:+.3f} ({a_p}) & {r['n_items']} & "
                    f"{r['h10b_rho']:+.3f} ({b_p})" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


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
        raise SystemExit(f"11_build_h10_activity_popularity_crosscheck.py: no groups found "
                          f"for coverage in {cfg.config_path}")

    out_dir = cfg.out_dir("rq2", "h10_activity_popularity_crosscheck")
    csv_path = out_dir / "h10_summary.csv"
    tex_path = out_dir / "h10_summary.tex"
    if skip.already_done(csv_path, tex_path, force=args.force):
        print(f"11_build_h10_activity_popularity_crosscheck.py: already computed, skipping "
              f"({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "scipy"], cfg)  # scipy: divergence_stats' Spearman test

    payloads = [(cfg.paths["results_dir"], cfg.paths["dataset_dir"], model, dataset, protocol,
               k, alpha, min_n) for (model, dataset, protocol) in groups]
    results = parallel.run_parallel(_process_group, payloads, cfg, use_processes=True,
                                    desc="11_build_h10_activity_popularity_crosscheck.py: "
                                         "per-group raw-recs scan")
    rows = [r for r, _, _ in results]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    for r, per_user_rows, per_item_rows in results:
        _write_csv(out_dir / "h10a_per_user" / f"{r['group']}.csv", per_user_rows)
        _write_csv(out_dir / "h10b_per_item" / f"{r['group']}.csv", per_item_rows)
    print(f"wrote {out_dir}/h10a_per_user/*.csv, {out_dir}/h10b_per_item/*.csv")

    tex_path.write_text(_table_tex(rows, alpha))
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
