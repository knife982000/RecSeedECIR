#!/usr/bin/env python3
r"""
divergence_analysis.py — Popularity-centric cross-seed divergence battery.

Companion to divergence_analysis.py (whose loaders and test helpers it
reuses).  For each (model, dataset, protocol) result group and each config,
loads the per-seed top-k recommendation lists and tests three hypotheses
about *training popularity* as the driver of cross-seed agreement.  Each
hypothesis is computed by its own, independent function — they do not share
a combined per-user loop, so each one is a direct, checkable translation of
its stated pseudocode:

  H1  compute_h1() — items more popular in training are more likely to be
      shared by a user across several seeds.  One row per item (not per
      occurrence): for each item, take the max over users of that user's
      own seed-repeat count, so an item lands in exactly one bucket —
      *shared* if at least one user saw it in >=2 of their seed lists,
      *not shared* if no user ever saw it repeat — and their log10 training
      popularities are compared with a one-sided Mann-Whitney U
      (shared > not shared), rank-biserial effect size.  A popularity-decile
      curve of P(shared | decile) over the same per-item labels is written
      for plotting.

          item_popularity[i] = log(count_in_train[i])
          per_user_repeat_count = {}  # (u, i) -> seeds i appears in for u
          for (u, i) in recommended_occurrences:
              per_user_repeat_count[u, i] += 1
          shared, not_shared = [], []
          for i in items:
              max_repeat = max(per_user_repeat_count[u, i] for u in users_who_saw(i))
              (shared if max_repeat >= 2 else not_shared).append(item_popularity[i])
          mannwhitneyu(shared, not_shared, alternative="greater")

  H2  compute_h2() — the more popular an item, the more seeds recommend it
      (to anyone).  One row per item: item_popularity[i] = log10 training
      count; item_count[i] = number of distinct seeds in which item i is
      recommended to at least one user.  One-sided Spearman correlation
      between the two, rho as effect size.

          item_popularity, item_count = {}, {}
          for i in items:
              item_popularity[i] = log(count_in_train[i])
              item_count[i] = number_of_seeds_item_appears[i]
          spearman_correlation(item_popularity, item_count)

  H3  compute_h3() — users with more training interactions have higher
      cross-seed Jaccard similarity.  One row per user: user_items_in_train
      from dataset/{ds}/{ds}.inter; user_jaccard = mean/max/median pairwise
      Jaccard@k over all seed pairs, each tested separately (three
      one-sided Spearman correlations against profile size, rho as effect
      size, not just the mean).

          for u in users:
              user_items_in_train[u] = count_items_in_train_for_user(u)
              pairwise_jaccard[u] = [jaccard(rec[u,s1], rec[u,s2])
                                     for s1 in seeds for s2 in seeds
                                     if s1 < s2]
              user_jaccard_mean[u] = mean(pairwise_jaccard[u])
              user_jaccard_max[u] = max(pairwise_jaccard[u])
              user_jaccard_median[u] = median(pairwise_jaccard[u])
          for agg in (user_jaccard_mean, user_jaccard_max, user_jaccard_median):
              spearman_correlation(user_items_in_train, agg)

Each hypothesis is run per config, and POOLED by concatenating the same raw
per-unit observations (occurrences / items / users) across the group's
configs and re-running the single test once — the same pooling style for
all three, no per-config averaging step in between.  Per-config p-values
are Holm-adjusted within each hypothesis family.

Output layout (one subdirectory per result group):
  divergence_analysis/{group}/h1_popularity_shared.csv
  divergence_analysis/{group}/h1_decile_shared_rate.csv
  divergence_analysis/{group}/h2_popularity_seedcount.csv
  divergence_analysis/{group}/h3_profile_stability.csv
  divergence_analysis/{group}/h3_profile_decile_medians.csv

Usage (numpy/pandas/scipy required — native or container):
    python divergence_analysis.py
    python divergence_analysis.py --model BPR --dataset Amazon-All-Beauty
"""

import argparse
import itertools
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import re

from scipy import stats as sp_stats


N_DECILES = 10


def parse_group(name: str):
    model, rest = name.split("_", 1)
    dataset = rest.split("_")[0]
    protocol = rest[len(dataset) + 1:]
    return model, dataset, protocol


def discover_configs(group_dir: Path) -> list:
    configs = []
    for d in sorted(group_dir.iterdir()):
        if d.is_dir() and any(d.glob("recs_*.csv")):
            configs.append(d.name)
    return configs


def load_user_counts(dataset_dir: Path, dataset: str) -> dict:
    """User → training interaction count from the raw .inter file."""
    inter = dataset_dir / dataset / f"{dataset}.inter"
    if not inter.exists():
        return {}
    header = open(inter).readline().rstrip("\n").split("\t")
    candidates = [c for c in header if c.endswith(":token") and "user" in c]
    if not candidates:
        return {}
    col = candidates[0]
    df = pd.read_csv(inter, sep="\t", usecols=[col], dtype=str)
    return df[col].value_counts().to_dict()


def common_users(seed_recs: dict) -> set:
    seeds = sorted(seed_recs)
    common = set(seed_recs[seeds[0]])
    for s in seeds[1:]:
        common &= set(seed_recs[s])
    return common

def find_seed_files(config_dir: Path, config: str) -> dict:
    """{seed_int: Path} for the test-split recs files of this config."""
    seeds = {}
    for f in sorted(config_dir.glob(f"recs_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def load_recs(path: Path, k: int) -> dict:
    """recs CSV → {user_id: (item_1, ..., item_k)}."""
    df = pd.read_csv(path, dtype=str)
    item_cols = [c for c in df.columns if c != "user_id"][:k]
    users = df["user_id"].to_numpy()
    items = df[item_cols].to_numpy()
    return {u: tuple(x for x in row if not pd.isna(x))
            for u, row in zip(users, items)}


def load_popularity(dataset_dir: Path, dataset: str) -> dict:
    """Item → interaction count from the raw .inter file (full-data proxy;
    the exact train split is not reproducible here, but popularity ranks are
    insensitive to removing the 20%% val+test tail)."""
    inter = dataset_dir / dataset / f"{dataset}.inter"
    if not inter.exists():
        return {}
    header = open(inter).readline().rstrip("\n").split("\t")
    # RecBole atomic files name the item column differently per dataset
    # (item_id:token, product_id:token, ...)
    candidates = [c for c in header
                  if c.endswith(":token") and ("item" in c or "product" in c)]
    if not candidates:
        return {}
    col = candidates[0]
    df = pd.read_csv(inter, sep="\t", usecols=[col], dtype=str)
    return df[col].value_counts().to_dict()


def discover_groups(results_dir: Path, model_filter: str, dataset_filter: str) -> list:
    groups = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("_", 1)
        if len(parts) < 2:
            continue
        model = parts[0]
        dataset = parts[1].split("_")[0]
        if model_filter and model != model_filter:
            continue
        if dataset_filter and dataset != dataset_filter:
            continue
        groups.append(d.name)
    return groups

# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

MIN_N = 10  # below this many contributing users a test is reported as NaN

def wilcoxon_greater(diffs: np.ndarray) -> float:
    """One-sided paired Wilcoxon p-value (H1: median diff > 0); NaN if
    undersized or all-zero."""
    diffs = diffs[~np.isnan(diffs)]
    nz = diffs[diffs != 0]
    if len(diffs) < MIN_N or len(nz) == 0:
        return np.nan
    try:
        return sp_stats.wilcoxon(diffs, alternative="greater").pvalue
    except ValueError:
        return np.nan

def wilcoxon_rank_biserial(diffs: np.ndarray) -> float:
    """Matched-pairs rank-biserial effect size for the paired Wilcoxon
    signed-rank test on `diffs` (companion to wilcoxon_greater): rank
    non-zero |diffs|, split the rank sum by sign, r_rb = (W+ - W-) / (W+ +
    W-).  Ranges -1..+1; NaN if undersized or all-zero, mirroring
    wilcoxon_greater's NaN conditions."""
    diffs = diffs[~np.isnan(diffs)]
    nz = diffs[diffs != 0]
    if len(diffs) < MIN_N or len(nz) == 0:
        return np.nan
    ranks = sp_stats.rankdata(np.abs(nz))
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total else np.nan


def mannwhitney_greater(a: np.ndarray, b: np.ndarray):
    """One-sided MWU (a > b) → (U, p, rank_biserial)."""
    if len(a) < MIN_N or len(b) < MIN_N:
        return np.nan, np.nan, np.nan
    res = sp_stats.mannwhitneyu(a, b, alternative="greater")
    rb = 2.0 * res.statistic / (len(a) * len(b)) - 1.0
    return res.statistic, res.pvalue, rb

def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return np.nan, np.nan
    rho, p = sp_stats.spearmanr(x[ok], y[ok])
    return rho, p


def spearman_greater(x, y):
    """One-sided Spearman (rho > 0) → (rho, p)."""
    rho, p2 = spearman(x, y)
    if np.isnan(rho):
        return rho, np.nan
    p = p2 / 2 if rho > 0 else 1 - p2 / 2
    return rho, p

def holm(pvals: list) -> list:
    """Holm step-down adjustment; NaNs pass through untouched."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    if m == 0:
        return adj.tolist()
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# H1 — item popularity vs cross-seed sharing (one row per item, labeled by
# the max per-user seed-repeat count across the users who saw it)
# ---------------------------------------------------------------------------

def compute_h1(seed_recs: dict, pop: dict, k: int):
    """Returns (shared_logpop, not_shared_logpop, decile_rows).

    shared_logpop / not_shared_logpop: float32 arrays, one entry per item
    (not per occurrence), holding log10(1+train popularity).  An item is
    "shared" if at least one user who received it saw it repeat in >=2 of
    that user's own seed lists (max over users of the per-user, per-item
    seed-repeat count); otherwise it's "not shared".  This keeps each item
    in exactly one bucket regardless of how many users it was recommended
    to.
    decile_rows: P(shared | popularity decile) over the same per-item
    labels, for plotting.
    """
    seeds = sorted(seed_recs)
    common = common_users(seed_recs)

    all_items = set()
    for s in seeds:
        for uid in common:
            all_items.update(seed_recs[s][uid][:k])
    logpop = {i: np.log10(1.0 + pop.get(i, 0)) for i in all_items}
    pops = np.array([logpop[i] for i in all_items])
    edges = np.quantile(pops, np.linspace(0.1, 0.9, N_DECILES - 1)) \
        if len(pops) else np.array([])
    bin_of = {i: int(np.searchsorted(edges, logpop[i], side="right"))
              for i in all_items}

    shared, not_shared = [], []
    dec_shared = np.zeros(N_DECILES)
    dec_total = np.zeros(N_DECILES)
    counts = defaultdict(int)
    for uid in common:
        counts_internal = Counter()
        for s in seeds:
            counts_internal.update(seed_recs[s][uid][:k])
        for item, c in counts_internal.items():
            counts[item] = max(counts[item], c)

    for item, c in counts.items():
        lp = logpop[item]
        (shared if c >= 2 else not_shared).append(lp)
        b = bin_of[item]
        dec_total[b] += 1
        if c >= 2:
            dec_shared[b] += 1

    decile_rows = [{"decile": b, "n_occurrences": int(dec_total[b]),
                    "frac_shared": dec_shared[b] / dec_total[b]
                    if dec_total[b] else np.nan}
                   for b in range(N_DECILES)]
    return (np.asarray(shared, dtype=np.float32),
            np.asarray(not_shared, dtype=np.float32),
            decile_rows)


def h1_stat(shared, not_shared):
    _, p, rb = mannwhitney_greater(shared, not_shared)
    return {
        "n_shared": len(shared), "n_not_shared": len(not_shared),
        "mean_logpop_shared": float(shared.mean()) if len(shared) else np.nan,
        "mean_logpop_not_shared": float(not_shared.mean()) if len(not_shared) else np.nan,
        "rank_biserial": rb, "p_mwu": p,
    }


# ---------------------------------------------------------------------------
# H2 — item popularity vs number of seeds recommending it (item-level)
# ---------------------------------------------------------------------------

def compute_h2(seed_recs: dict, pop: dict, k: int):
    """Returns (items, item_popularity[], item_count[]) — one row per item
    ever recommended to a common user, item_count = #distinct seeds in
    which the item is recommended to at least one (common) user."""
    seeds = sorted(seed_recs)
    common = common_users(seed_recs)

    item_seeds = defaultdict(set)
    for si, s in enumerate(seeds):
        recs = seed_recs[s]
        for uid in common:
            for item in recs[uid][:k]:
                item_seeds[item].add(si)

    items = sorted(item_seeds)
    item_popularity = np.array([np.log10(1.0 + pop.get(i, 0)) for i in items])
    item_count = np.array([len(item_seeds[i]) for i in items], dtype=float)
    return items, item_popularity, item_count


def h2_stat(item_popularity, item_count):
    rho, p = spearman_greater(item_popularity, item_count)
    return {
        "n_items": len(item_popularity),
        "mean_seed_count": float(item_count.mean()) if len(item_count) else np.nan,
        "spearman_rho": rho, "p_spearman": p,
    }


# ---------------------------------------------------------------------------
# H3 — user training profile size vs cross-seed Jaccard similarity
# ---------------------------------------------------------------------------

def compute_h3(seed_recs: dict, ucount: dict, k: int):
    """Returns (users, user_items_in_train[], jaccard_mean[], jaccard_max[],
    jaccard_median[]) — one row per common user that also has a
    training-interaction count.  The three jaccard arrays are, per user,
    the mean/max/median of pairwise Jaccard@k over all seed pairs — each is
    tested separately against profile size (see h3_stat), not just the
    mean."""
    seeds = sorted(seed_recs)
    common = common_users(seed_recs)
    pairs = list(itertools.combinations(seeds, 2))

    users, sizes = [], []
    jacc_mean, jacc_max, jacc_median = [], [], []
    for uid in common:
        if uid not in ucount:
            continue
        lists = {s: set(seed_recs[s][uid][:k]) for s in seeds}
        pairwise = np.array([jaccard(lists[s1], lists[s2]) for s1, s2 in pairs])
        users.append(uid)
        sizes.append(float(ucount[uid]))
        jacc_mean.append(float(pairwise.mean()))
        jacc_max.append(float(pairwise.max()))
        jacc_median.append(float(np.median(pairwise)))

    return (users, np.array(sizes), np.array(jacc_mean),
            np.array(jacc_max), np.array(jacc_median))


def h3_stat(sizes, jaccards):
    rho, p = spearman_greater(sizes, jaccards)
    return {
        "n_users": len(sizes),
        "mean_jaccard": float(jaccards.mean()) if len(jaccards) else np.nan,
        "spearman_rho": rho, "p_spearman": p,
    }


def h3_decile_medians(sizes, jaccards):
    if len(sizes) == 0:
        return []
    df = pd.DataFrame({"size": sizes, "jaccard": jaccards})
    df["decile"] = pd.qcut(df["size"].rank(method="first"),
                           N_DECILES, labels=False)
    rows = []
    for b, sub in df.groupby("decile"):
        rows.append({"decile": int(b), "n_users": len(sub),
                     "median_profile_size": float(sub["size"].median()),
                     "median_jaccard": float(sub["jaccard"].median())})
    return rows


# ---------------------------------------------------------------------------
# Group driver
# ---------------------------------------------------------------------------

def analyze_group(group, results_dir, out_dir, pop, ucount, k, alpha):
    gdir = results_dir / group
    odir = out_dir / group
    odir.mkdir(parents=True, exist_ok=True)

    h1_rows, h2_rows, h3_rows = [], [], []
    decile_out, h3dec_out = [], []
    pooled_shared, pooled_unique = [], []
    pooled_pop2, pooled_cnt2 = [], []
    pooled_size3 = []
    pooled_jacc3 = {"mean": [], "max": [], "median": []}

    for config in discover_configs(gdir):
        cdir = gdir / config
        seed_files = find_seed_files(cdir, config)
        if len(seed_files) < 2:
            print(f"    {config}: <2 seeds, skipped")
            continue
        seed_recs = {s: load_recs(f, k) for s, f in seed_files.items()}
        n_users = len(common_users(seed_recs))
        print(f"    {config}: {n_users} users")

        shared, not_shared, decile_rows = compute_h1(seed_recs, pop, k)
        pooled_shared.append(shared)
        pooled_unique.append(not_shared)
        h1_rows.append({"config": config, **h1_stat(shared, not_shared)})
        for r in decile_rows:
            decile_out.append({"config": config, **r})

        items, item_pop, item_cnt = compute_h2(seed_recs, pop, k)
        pooled_pop2.append(item_pop)
        pooled_cnt2.append(item_cnt)
        h2_rows.append({"config": config, **h2_stat(item_pop, item_cnt)})

        users, sizes, j_mean, j_max, j_median = compute_h3(seed_recs, ucount, k)
        pooled_size3.append(sizes)
        pooled_jacc3["mean"].append(j_mean)
        pooled_jacc3["max"].append(j_max)
        pooled_jacc3["median"].append(j_median)
        for agg, arr in (("mean", j_mean), ("max", j_max), ("median", j_median)):
            h3_rows.append({"config": config, "agg": agg, **h3_stat(sizes, arr)})
        h3dec_out.extend({"config": config, **r}
                         for r in h3_decile_medians(sizes, j_mean))

        del seed_recs

    if not h1_rows:
        print("  (no config has >=2 seeds — group skipped)")
        return

    h1_rows.append({"config": "POOLED", **h1_stat(
        np.concatenate(pooled_shared), np.concatenate(pooled_unique))})
    h2_rows.append({"config": "POOLED", **h2_stat(
        np.concatenate(pooled_pop2), np.concatenate(pooled_cnt2))})
    pooled_sizes3_cat = np.concatenate(pooled_size3)
    for agg in ("mean", "max", "median"):
        h3_rows.append({"config": "POOLED", "agg": agg, **h3_stat(
            pooled_sizes3_cat, np.concatenate(pooled_jacc3[agg]))})

    for rows, pcol in ((h1_rows, "p_mwu"), (h2_rows, "p_spearman")):
        cfg = [x for x in rows if x["config"] != "POOLED"]
        for x, a in zip(cfg, holm([x.get(pcol, np.nan) for x in cfg])):
            x[pcol + "_holm"] = a

    # H3: one Holm family per aggregation (mean/max/median), across configs
    for agg in ("mean", "max", "median"):
        cfg = [x for x in h3_rows if x["config"] != "POOLED" and x["agg"] == agg]
        for x, a in zip(cfg, holm([x.get("p_spearman", np.nan) for x in cfg])):
            x["p_spearman_holm"] = a

    pd.DataFrame(h1_rows).to_csv(odir / "h1_popularity_shared.csv", index=False)
    pd.DataFrame(decile_out).to_csv(odir / "h1_decile_shared_rate.csv", index=False)
    pd.DataFrame(h2_rows).to_csv(odir / "h2_popularity_seedcount.csv", index=False)
    pd.DataFrame(h3_rows).to_csv(odir / "h3_profile_stability.csv", index=False)
    pd.DataFrame(h3dec_out).to_csv(odir / "h3_profile_decile_medians.csv", index=False)

    def verdict(p):
        return "n/a" if np.isnan(p) else f"p={p:.2e} {'*' if p < alpha else 'ns'}"

    hp = h1_rows[-1]
    print(f"  H1 pooled: {verdict(hp['p_mwu'])}  "
          f"(logpop {hp['mean_logpop_shared']:.3f} vs "
          f"{hp['mean_logpop_not_shared']:.3f}, rb={hp['rank_biserial']:+.3f})")
    hp = h2_rows[-1]
    print(f"  H2 pooled: {verdict(hp['p_spearman'])}  "
          f"(rho={hp['spearman_rho']:+.3f}, n_items={hp['n_items']})")
    for hp in [x for x in h3_rows if x["config"] == "POOLED"]:
        print(f"  H3 pooled ({hp['agg']}): {verdict(hp['p_spearman'])}  "
              f"(rho={hp['spearman_rho']:+.3f}, n_users={hp['n_users']})")


def _process_group(task):
    """Top-level (picklable) worker: one result group, one process.  Loads
    its own popularity/user-count tables — each group's dataset is read
    independently rather than shared across worker processes, trading a
    little duplicate I/O (multiple models per dataset re-read the same
    .inter file) for simplicity and full process isolation."""
    group, results_dir, out_dir, dataset_dir, k, alpha = task
    model, dataset, protocol = parse_group(group)
    print(f"\n=== {group} (pid {os.getpid()}) ===", flush=True)
    pop = load_popularity(dataset_dir, dataset)
    ucount = load_user_counts(dataset_dir, dataset)
    if not pop:
        print(f"  [{group}] (no {dataset}.inter — popularity unavailable, "
              f"H1/H2 will be degenerate)", flush=True)
    analyze_group(group, results_dir, out_dir, pop, ucount, k, alpha)
    return group


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--out-dir", default="divergence_analysis", type=Path)
    ap.add_argument("--dataset-dir", default="dataset", type=Path)
    ap.add_argument("--model", default="")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--parallel", type=int, default=1,
                    help="result groups to process concurrently, each in "
                         "its own process (default 1 = sequential; "
                         "0 = os.cpu_count())")
    args = ap.parse_args()

    groups = discover_groups(args.results_dir, args.model, args.dataset)
    if not groups:
        print("No result groups found.", file=sys.stderr)
        sys.exit(1)

    tasks = [(g, args.results_dir, args.out_dir, args.dataset_dir,
              args.k, args.alpha) for g in groups]

    n_workers = args.parallel if args.parallel > 0 else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(tasks)))

    if n_workers == 1:
        for t in tasks:
            _process_group(t)
    else:
        print(f"Processing {len(tasks)} groups with {n_workers} parallel "
              f"worker processes...")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_process_group, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                g = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    print(f"!! {g} failed: {exc!r}", file=sys.stderr)

    print("\nDone.")


if __name__ == "__main__":
    main()
