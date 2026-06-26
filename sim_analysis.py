#!/usr/bin/env python3
"""
sim_analysis.py — Cross-seed recommendation list agreement analysis.

For each (model, dataset, confname) result group and each hyperparameter
configuration within it, loads the per-seed top-k recommendation lists
(recs_*_seed_N.csv / recs_val_*_seed_N.csv) and computes three agreement
metrics across all seed pairs:

  Jaccard@k  — |A ∩ B| / |A ∪ B|  (set-level, rank-agnostic)
  AO@k       — Average Overlap: (1/k) Σᵢ₌₁ᵏ |A[:i] ∩ B[:i]| / i
               (rank-sensitive: disagreements near the top penalised more)
  Item exposure stability — for each item: across n seeds it is either
               recommended or not.  Items with 0 < exposure_count < n_seeds
               are "unstable".  Outputs pct always/never/unstable and mean
               exposure rate among unstable items.

Metrics are computed per user and then averaged across users, then pairwise
statistics are aggregated per config.

Three statistical tests are also run:

  Vs-random test   — one-sample t-test of each config's pairwise Jaccard/AO
                     against the theoretical random-recommendation baseline
                     E[Jaccard] = k/(2N−k), E[AO] = (k+1)/(2N).
  Kruskal-Wallis   — non-parametric test across all configs: does hyperparameter
                     choice significantly affect recommendation stability?
  Perf-agreement   — Spearman ρ between per-config mean agreement (Jaccard, AO)
                     and per-config mean performance (NDCG, recall, …), read
                     from the metrics_*.csv files already in results/.

Output layout (one subdirectory per result group):
  sim_analysis/{group}/pairwise_{split}.csv    — one row per (config, seed_a, seed_b)
  sim_analysis/{group}/summary_{split}.csv     — one row per config: mean/std/min/max
  sim_analysis/{group}/item_stability_{split}.csv — per config × item
  sim_analysis/{group}/config_stats_{split}.csv   — per config: vs-random t-test
  sim_analysis/{group}/global_stats_{split}.csv   — one row: Kruskal-Wallis result
  sim_analysis/{group}/perf_corr_{split}.csv      — per metric: Spearman ρ vs agreement

Usage (runs outside the container — no RecBole dependency):
    python sim_analysis.py
    python sim_analysis.py --model BPR --dataset ml-100k
    python sim_analysis.py --k 5 --results-dir results --out-dir sim_analysis
"""

import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def discover_groups(results_dir: Path, model_filter: str, dataset_filter: str) -> list:
    groups = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        if model_filter and not name.lower().startswith(model_filter.lower() + "_"):
            continue
        if dataset_filter and f"_{dataset_filter}_" not in name and not name.endswith(f"_{dataset_filter}"):
            continue
        groups.append(name)
    return groups


def discover_configs(group_dir: Path) -> list:
    """Return sorted list of config subdirectory names that contain recs files."""
    configs = []
    for d in sorted(group_dir.iterdir()):
        if not d.is_dir():
            continue
        if any(d.glob("recs_*.csv")):
            configs.append(d.name)
    return configs


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_recs(path: Path) -> dict:
    """Load a recs CSV → {user_id: [item_1, ..., item_k]} (items as strings)."""
    df = pd.read_csv(path, dtype=str)
    item_cols = [c for c in df.columns if c != "user_id"]
    result = {}
    for _, row in df.iterrows():
        uid = row["user_id"]
        items = [row[c] for c in item_cols if pd.notna(row[c])]
        result[uid] = items
    return result


def find_seed_files(config_dir: Path, split: str) -> dict:
    """Return {seed_int: Path} for all recs files of the given split in config_dir."""
    prefix = "recs_val_" if split == "val" else "recs_"
    exclude = "recs_val_"
    seeds = {}
    for f in sorted(config_dir.glob("*.csv")):
        if not f.name.startswith(prefix):
            continue
        if split != "val" and f.name.startswith(exclude):
            continue
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


# ---------------------------------------------------------------------------
# Per-user agreement metrics
# ---------------------------------------------------------------------------

def jaccard_at_k(a: list, b: list, k: int) -> float:
    sa, sb = set(a[:k]), set(b[:k])
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def average_overlap(a: list, b: list, k: int) -> float:
    """Rank-sensitive overlap: mean of |prefix_i(A) ∩ prefix_i(B)| / i for i=1..k."""
    total = 0.0
    for i in range(1, k + 1):
        sa, sb = set(a[:i]), set(b[:i])
        total += len(sa & sb) / i
    return total / k


# ---------------------------------------------------------------------------
# Per-config analysis
# ---------------------------------------------------------------------------

def analyze_split(config_dir: Path, run_name: str, split: str, k: int) -> tuple:
    """
    Returns (pairwise_df, item_df) for one config × split, or (None, None) if
    fewer than 2 seeds found.

    pairwise_df columns: seed_a, seed_b, mean_jaccard, mean_ao
    item_df columns: item_id, exposure_count, n_seeds, exposure_rate
    """
    seed_files = find_seed_files(config_dir, split)
    if len(seed_files) < 2:
        return None, None

    # Load all seeds
    seed_recs = {seed: load_recs(path) for seed, path in sorted(seed_files.items())}
    seeds = sorted(seed_recs.keys())
    n_seeds = len(seeds)

    # Pairwise metrics (per user, averaged)
    pair_rows = []
    for sa, sb in itertools.combinations(seeds, 2):
        recs_a = seed_recs[sa]
        recs_b = seed_recs[sb]
        common_users = set(recs_a) & set(recs_b)
        if not common_users:
            continue
        jacc_vals, ao_vals = [], []
        for uid in common_users:
            jacc_vals.append(jaccard_at_k(recs_a[uid], recs_b[uid], k))
            ao_vals.append(average_overlap(recs_a[uid], recs_b[uid], k))
        pair_rows.append({
            "seed_a": sa,
            "seed_b": sb,
            "n_users": len(common_users),
            "mean_jaccard": float(np.mean(jacc_vals)),
            "mean_ao": float(np.mean(ao_vals)),
        })

    pairwise_df = pd.DataFrame(pair_rows) if pair_rows else None

    # Item exposure stability: for each item, count seeds it appears in
    all_users = set().union(*[set(r.keys()) for r in seed_recs.values()])
    item_counts: dict = {}
    for seed, recs in seed_recs.items():
        seen = set()
        for uid, items in recs.items():
            for item in items[:k]:
                seen.add(item)
        for item in seen:
            item_counts[item] = item_counts.get(item, 0) + 1

    # Items that never appeared are not in item_counts; include a count for
    # items that appeared in at least one seed.
    item_rows = []
    for item, count in sorted(item_counts.items()):
        item_rows.append({
            "item_id": item,
            "exposure_count": count,
            "n_seeds": n_seeds,
            "exposure_rate": count / n_seeds,
        })
    item_df = pd.DataFrame(item_rows) if item_rows else None

    return pairwise_df, item_df


def summarize_pairwise(pairwise_df: pd.DataFrame) -> dict:
    """Aggregate pairwise metrics across all seed pairs."""
    if pairwise_df is None or pairwise_df.empty:
        return {}
    row = {}
    for col in ["mean_jaccard", "mean_ao"]:
        vals = pairwise_df[col]
        row[f"{col}_mean"] = float(vals.mean())
        row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        row[f"{col}_min"] = float(vals.min())
        row[f"{col}_max"] = float(vals.max())
    return row


def summarize_item_stability(item_df: pd.DataFrame) -> dict:
    """Summarize item stability: pct always/never/unstable."""
    if item_df is None or item_df.empty:
        return {}
    n_seeds = int(item_df["n_seeds"].iloc[0])
    total = len(item_df)
    n_always = int((item_df["exposure_count"] == n_seeds).sum())
    n_never = 0  # never-exposed items not in the table by construction
    n_unstable = total - n_always - n_never
    unstable = item_df[(item_df["exposure_count"] > 0) & (item_df["exposure_count"] < n_seeds)]
    return {
        "n_items_seen": total,
        "pct_always": 100.0 * n_always / total if total else float("nan"),
        "pct_unstable": 100.0 * n_unstable / total if total else float("nan"),
        "mean_exposure_rate_unstable": float(unstable["exposure_rate"].mean()) if not unstable.empty else float("nan"),
    }


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def random_baseline(k: int, n_items: int) -> tuple:
    """
    Theoretical expected Jaccard and AO for two independent uniform random
    top-k lists drawn from a catalog of n_items items.

      E[Jaccard] = k / (2*n_items - k)
      E[AO]      = (k + 1) / (2 * n_items)
    """
    e_jacc = k / (2 * n_items - k)
    e_ao   = (k + 1) / (2 * n_items)
    return e_jacc, e_ao


def ttest_vs_random(values: list, baseline: float) -> tuple:
    """One-sample t-test of observed pairwise values against a fixed baseline."""
    if len(values) < 2:
        return float("nan"), float("nan")
    t, p = sp_stats.ttest_1samp(values, popmean=baseline)
    return float(t), float(p)


def kruskal_wallis(groups: dict) -> tuple:
    """
    Kruskal-Wallis H-test across configs. groups = {config: [values]}.
    Returns (H, p). Requires at least 2 configs with data.
    """
    arrays = [v for v in groups.values() if len(v) >= 1]
    if len(arrays) < 2:
        return float("nan"), float("nan")
    h, p = sp_stats.kruskal(*arrays)
    return float(h), float(p)


def load_perf_metrics(config_dir: Path, split: str) -> dict:
    """
    Load all per-seed metrics CSVs for a config, average each metric over
    seeds (per user), then take the grand mean across users.
    Returns {metric_col: mean_value} or {} if no files found.
    """
    prefix = "metrics_val_" if split == "val" else "metrics_"
    exclude = "metrics_val_"
    seed_dfs = []
    for f in sorted(config_dir.glob("*.csv")):
        if not f.name.startswith(prefix):
            continue
        if split != "val" and f.name.startswith(exclude):
            continue
        if re.search(r"_seed_\d+\.csv$", f.name):
            seed_dfs.append(pd.read_csv(f))
    if not seed_dfs:
        return {}
    combined = pd.concat(seed_dfs, ignore_index=True)
    metric_cols = [c for c in combined.columns if c != "user_id"]
    user_means = combined.groupby("user_id")[metric_cols].mean()
    return {col: float(user_means[col].mean()) for col in metric_cols}


def perf_agreement_spearman(config_agreement: dict, config_perf: dict) -> list:
    """
    Spearman ρ between per-config mean agreement and per-config mean performance.

    config_agreement: {config: {"jaccard": float, "ao": float}}
    config_perf:      {config: {metric_col: float}}

    Returns list of dicts (one per metric col).
    """
    shared_configs = [c for c in config_agreement if c in config_perf]
    if len(shared_configs) < 3:
        return []

    jacc_vals = [config_agreement[c]["jaccard"] for c in shared_configs]
    ao_vals   = [config_agreement[c]["ao"]      for c in shared_configs]

    metric_cols = list(next(iter(config_perf.values())).keys())
    rows = []
    for col in metric_cols:
        perf_vals = [config_perf[c][col] for c in shared_configs]
        rho_j, p_j = sp_stats.spearmanr(jacc_vals, perf_vals)
        rho_a, p_a = sp_stats.spearmanr(ao_vals,   perf_vals)
        rows.append({
            "metric":       col,
            "jaccard_rho":  float(rho_j),
            "jaccard_p":    float(p_j),
            "ao_rho":       float(rho_a),
            "ao_p":         float(p_a),
            "n_configs":    len(shared_configs),
        })
    return rows


# ---------------------------------------------------------------------------
# Group-level orchestration
# ---------------------------------------------------------------------------

def analyze_group(results_dir: Path, group: str, k: int, out_dir: Path) -> None:
    group_dir = results_dir / group
    out = out_dir / group
    marker = out / "pairwise_test.csv"

    if marker.exists():
        print(f"  Already analysed (found {marker}). Skipping.")
        return

    configs = discover_configs(group_dir)
    if not configs:
        print(f"  No configs with recs files found.", file=sys.stderr)
        return

    print(f"  {len(configs)} config(s), k={k}")
    out.mkdir(parents=True, exist_ok=True)

    for split in ("test", "val"):
        pair_rows, summary_rows, item_rows = [], [], []
        # per-config data needed for statistical tests
        config_pairwise: dict = {}   # config -> list of per-pair Jaccard values
        config_pairwise_ao: dict = {}
        config_agreement: dict = {}  # config -> {jaccard, ao} means
        config_perf: dict = {}       # config -> {metric_col: mean}
        n_items_seen_any = 0

        for config in configs:
            config_dir = group_dir / config
            pairwise_df, item_df = analyze_split(config_dir, config, split, k)

            if pairwise_df is None:
                print(f"    [{split}] {config}: fewer than 2 seeds, skipping.")
                continue

            print(f"    [{split}] {config}: {len(pairwise_df)} seed pair(s).")

            pairwise_df.insert(0, "config", config)
            pair_rows.append(pairwise_df)

            summary = summarize_pairwise(pairwise_df)
            stability = summarize_item_stability(item_df)
            summary_rows.append({"config": config, **summary, **stability})

            if item_df is not None:
                item_df.insert(0, "config", config)
                item_rows.append(item_df)
                n_items_seen_any = max(n_items_seen_any, int(item_df["item_id"].nunique()))

            config_pairwise[config]    = pairwise_df["mean_jaccard"].tolist()
            config_pairwise_ao[config] = pairwise_df["mean_ao"].tolist()
            config_agreement[config]   = {
                "jaccard": summary.get("mean_jaccard_mean", float("nan")),
                "ao":      summary.get("mean_ao_mean",      float("nan")),
            }
            config_perf[config] = load_perf_metrics(config_dir, split)

        if pair_rows:
            pd.concat(pair_rows, ignore_index=True).to_csv(out / f"pairwise_{split}.csv", index=False)
        if summary_rows:
            pd.DataFrame(summary_rows).to_csv(out / f"summary_{split}.csv", index=False)
        if item_rows:
            pd.concat(item_rows, ignore_index=True).to_csv(out / f"item_stability_{split}.csv", index=False)

        # ── Statistical tests ────────────────────────────────────────────────

        if config_pairwise:
            # Use n_items_seen as catalog size proxy if we don't have a better estimate.
            # The true catalog size is the number of unique items in recs across all seeds;
            # n_items_seen_any is a lower bound (only covers seen items).  For the random
            # baseline this is used only to produce a meaningful reference point.
            n_items = n_items_seen_any if n_items_seen_any > k else k + 1
            e_jacc, e_ao = random_baseline(k, n_items)

            config_stat_rows = []
            for config in config_pairwise:
                jv = config_pairwise[config]
                av = config_pairwise_ao[config]
                t_j, p_j = ttest_vs_random(jv, e_jacc)
                t_a, p_a = ttest_vs_random(av, e_ao)
                config_stat_rows.append({
                    "config":                config,
                    "n_pairs":               len(jv),
                    "random_jaccard_baseline": e_jacc,
                    "observed_jaccard_mean": float(np.mean(jv)),
                    "jaccard_delta":         float(np.mean(jv)) - e_jacc,
                    "jaccard_t":             t_j,
                    "jaccard_p":             p_j,
                    "random_ao_baseline":    e_ao,
                    "observed_ao_mean":      float(np.mean(av)),
                    "ao_delta":              float(np.mean(av)) - e_ao,
                    "ao_t":                  t_a,
                    "ao_p":                  p_a,
                })
            pd.DataFrame(config_stat_rows).to_csv(out / f"config_stats_{split}.csv", index=False)

            h_j, p_j = kruskal_wallis(config_pairwise)
            h_a, p_a = kruskal_wallis(config_pairwise_ao)
            pd.DataFrame([{
                "n_configs":      len(config_pairwise),
                "jaccard_H":      h_j,
                "jaccard_p":      p_j,
                "ao_H":           h_a,
                "ao_p":           p_a,
            }]).to_csv(out / f"global_stats_{split}.csv", index=False)

        if config_agreement and config_perf:
            corr_rows = perf_agreement_spearman(config_agreement, config_perf)
            if corr_rows:
                pd.DataFrame(corr_rows).to_csv(out / f"perf_corr_{split}.csv", index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Cross-seed recommendation agreement analysis (Jaccard, AO, item stability).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results-dir", default="results",      metavar="DIR")
    ap.add_argument("--out-dir",     default="sim_analysis", metavar="DIR")
    ap.add_argument("--model",       default=None,           help="Filter by model name prefix")
    ap.add_argument("--dataset",     default=None,           help="Filter by dataset name")
    ap.add_argument("--k",           type=int, default=10,   help="Recommendation list depth")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        return 1

    groups = discover_groups(results_dir, args.model or "", args.dataset or "")
    if not groups:
        print("No result groups found.")
        return 0

    print(f"Found {len(groups)} group(s).")
    for group in groups:
        print(f"\n{'='*60}")
        print(f"  Group: {group}")
        print(f"{'='*60}")
        analyze_group(results_dir, group, args.k, out_dir)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
