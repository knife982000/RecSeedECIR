#!/usr/bin/env python3
"""
analyze.py — RecSeed2 analysis script.

For each (model, dataset) group in results/, runs:

  1. Seed consistency:
       Friedman test across seeds for each (config, metric) —
       does seed initialization affect the per-user metric distribution?
       (Friedman is the correct repeated-measures test: same users appear in every seed.)

  2. Config comparison matrices (4 = val/test × row>col / col>row):
       Each cell (i,j): count of seeds where config_i outperforms config_j
       (by mean per-user metric), plus Wilcoxon significance flag.

  3. Val→test generalisation matrix:
       Each cell (i,j): c/b/a where
         a = combinations (si,sj) where val(row,si) > val(col,sj)
         b = combinations where val higher AND test higher
         c = combinations where Wilcoxon significant in BOTH splits (concordance count)

  4. [Supplementary] Validation-test rank correlation (Spearman per seed):
       If high, validation is a reliable guide for hyperparameter selection.

  5. [Supplementary] Best-by-validation oracle regret:
       How far is the val-chosen config from the optimal test config?

  6. [Supplementary] Top-k selection overlap:
       Among the top-k configs by validation, how many are also top-k by test?

Other potentially relevant experiments (not yet implemented):
  - Hyperparameter sensitivity / ANOVA: which HP axis drives the most variance?
  - Per-user ranking consistency between validation and test.
  - Effect size (rank-biserial r, Cohen's d) alongside p-values.
"""

import argparse
import re
import sys
from itertools import product as _product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr

# ── data loading ─────────────────────────────────────────────────────────────

def discover_groups(results_dir: Path, model_filter: str, dataset_filter: str) -> list:
    groups = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        # format: {model}_{dsname}_{confname}
        parts = d.name.split("_", 1)
        if len(parts) < 2:
            continue
        model = parts[0]
        dataset = parts[1].split("_")[0]  # dsname (may contain hyphens)
        if model_filter and model != model_filter:
            continue
        if dataset_filter and dataset != dataset_filter:
            continue
        groups.append(d.name)
    return groups


def load_group(results_dir: Path, group_name: str) -> dict:
    """
    Returns {config_name: {seed: {'test': DataFrame, 'val': DataFrame}}}
    DataFrames are indexed by user_id with metric columns.
    """
    group_dir = results_dir / group_name
    data = {}
    for config_dir in sorted(group_dir.iterdir()):
        if not config_dir.is_dir():
            continue
        cname = config_dir.name
        seeds = {}
        for f in sorted(config_dir.glob(f"metrics_{cname}_seed_*.csv")):
            m = re.search(r"_seed_(\d+)\.csv$", f.name)
            if not m:
                continue
            seed = int(m.group(1))
            val_f = config_dir / f"metrics_val_{cname}_seed_{seed}.csv"
            if not val_f.exists():
                continue
            try:
                seeds[seed] = {
                    "test": pd.read_csv(f, index_col="user_id"),
                    "val":  pd.read_csv(val_f, index_col="user_id"),
                }
            except Exception as exc:
                print(f"  Warning: failed to load {f}: {exc}", file=sys.stderr)
        if seeds:
            data[cname] = seeds
    return data


def get_metric_cols(data: dict, requested: list) -> list:
    sample = next(iter(next(iter(data.values())).values()))["test"]
    available = list(sample.columns)
    if not requested:
        return available
    missing = [m for m in requested if m not in available]
    if missing:
        print(f"  Warning: requested metrics not found: {missing}. Available: {available}",
              file=sys.stderr)
    return [c for c in requested if c in available]


def _user_mean_over_seeds(config_data: dict, split: str, col: str) -> pd.Series:
    """Per-user metric averaged over seeds for one config."""
    frames = [
        sd[split][col].dropna()
        for sd in config_data.values()
        if split in sd and col in sd[split]
    ]
    if not frames:
        return pd.Series(dtype=float)
    return pd.concat(frames).groupby(level=0).mean()


# ── statistical helpers ──────────────────────────────────────────────────────

def _wilcoxon_one_sided(a: np.ndarray, b: np.ndarray) -> float:
    """Wilcoxon signed-rank test, H1: a > b. Returns p-value."""
    diff = a - b
    if np.all(diff == 0):
        return 1.0
    try:
        _, p = wilcoxon(a, b, alternative="greater")
        return float(p)
    except ValueError:
        return float("nan")


def _wilcoxon_full(a: np.ndarray, b: np.ndarray) -> tuple:
    """Wilcoxon signed-rank test, H1: a > b. Returns (statistic, p_value)."""
    diff = a - b
    if np.all(diff == 0):
        return float("nan"), 1.0
    try:
        stat, p = wilcoxon(a, b, alternative="greater")
        return float(stat), float(p)
    except ValueError:
        return float("nan"), float("nan")


# ── analysis 1: seed consistency ─────────────────────────────────────────────

def analysis_seed_consistency(data: dict, cols: list, alpha: float) -> pd.DataFrame:
    """
    Friedman test: do per-user metrics differ across seeds (repeated-measures)?
    The same users appear in every seed (fixed dataset_seed), so Friedman is
    the correct non-parametric paired test (vs. Kruskal-Wallis which ignores pairing).
    """
    rows = []
    for cname, cdata in sorted(data.items()):
        for split in ("val", "test"):
            for col in cols:
                # collect per-seed Series, aligned to the intersection of user_ids
                series = [
                    sd[split][col].dropna()
                    for sd in cdata.values()
                    if split in sd and col in sd[split]
                ]
                if len(series) < 2:
                    continue
                # align: keep only users present in ALL seeds
                common = series[0].index
                for s in series[1:]:
                    common = common.intersection(s.index)
                if len(common) < 2:
                    continue
                arrays = [s.loc[common].values for s in series]
                try:
                    stat, p = friedmanchisquare(*arrays)
                except ValueError:
                    stat, p = float("nan"), float("nan")
                rows.append({
                    "config":       cname,
                    "split":        split,
                    "metric":       col,
                    "n_seeds":      len(arrays),
                    "n_users":      len(common),
                    "chi2_stat":    round(float(stat), 4) if not np.isnan(stat) else float("nan"),
                    "p_value":      float(p),
                    "significant":  bool(p < alpha) if not np.isnan(p) else False,
                })
    return pd.DataFrame(rows)


# ── analysis 2: config comparison matrices ───────────────────────────────────

def analysis_comparison_matrices(data: dict, col: str, alpha: float) -> dict:
    """
    Returns dict with keys 'val' and 'test'.  For each split:
      count_row_higher[i,j] = combinations (si,sj) where mean(config_i,si) > mean(config_j,sj)
      sig_row_higher[i,j]   = True if Wilcoxon(per-user means of i > j) p < alpha
      count_col_higher[i,j] = combinations (si,sj) where mean(config_j,sj) > mean(config_i,si)
      sig_col_higher[i,j]   = True if Wilcoxon(per-user means of j > i) p < alpha

    Counts cover all cross-seed combinations (n_seeds_i × n_seeds_j per pair).
    Significance is tested on per-user means averaged over all seeds (more powerful).
    """
    configs = sorted(data.keys())

    # per-seed aggregate (mean over users) and overall per-user mean (mean over seeds)
    seed_agg = {}   # (cname, split, seed) -> scalar
    user_mu  = {}   # (cname, split) -> pd.Series

    for cname, cdata in data.items():
        for split in ("val", "test"):
            frames = []
            for seed, sd in cdata.items():
                if split in sd and col in sd[split]:
                    v = sd[split][col].dropna()
                    seed_agg[(cname, split, seed)] = float(v.mean())
                    frames.append(v)
            if frames:
                user_mu[(cname, split)] = pd.concat(frames).groupby(level=0).mean()

    results = {}
    for split in ("val", "test"):
        cnt_r = pd.DataFrame(0,     index=configs, columns=configs, dtype=int)
        sig_r = pd.DataFrame(False, index=configs, columns=configs)
        cnt_c = pd.DataFrame(0,     index=configs, columns=configs, dtype=int)
        sig_c = pd.DataFrame(False, index=configs, columns=configs)

        for ci in configs:
            for cj in configs:
                if ci == cj:
                    continue
                # cross-seed combination counts
                ci_seeds = sorted({s for (c, sp, s) in seed_agg if c == ci and sp == split})
                cj_seeds = sorted({s for (c, sp, s) in seed_agg if c == cj and sp == split})
                n_r = sum(
                    seed_agg[(ci, split, si)] > seed_agg[(cj, split, sj)]
                    for si, sj in _product(ci_seeds, cj_seeds)
                )
                n_c = sum(
                    seed_agg[(cj, split, sj)] > seed_agg[(ci, split, si)]
                    for si, sj in _product(ci_seeds, cj_seeds)
                )
                cnt_r.loc[ci, cj] = n_r
                cnt_c.loc[ci, cj] = n_c

                # significance on per-user means averaged over seeds
                mu_i = user_mu.get((ci, split))
                mu_j = user_mu.get((cj, split))
                if mu_i is not None and mu_j is not None:
                    common_users = mu_i.index.intersection(mu_j.index)
                    xi = mu_i.loc[common_users].values
                    xj = mu_j.loc[common_users].values
                    sig_r.loc[ci, cj] = _wilcoxon_one_sided(xi, xj) < alpha
                    sig_c.loc[ci, cj] = _wilcoxon_one_sided(xj, xi) < alpha

        results[split] = {
            "count_row_higher": cnt_r,
            "sig_row_higher":   sig_r,
            "count_col_higher": cnt_c,
            "sig_col_higher":   sig_c,
        }
    return results


# ── analysis 3: val→test generalisation matrix ───────────────────────────────

def analysis_cross_split_matrix(data: dict, col: str, alpha: float) -> dict:
    """
    For each ordered pair (row config i, col config j), counts over ALL cross-seed
    combinations (si from config i) × (sj from config j):
      a = pairs where mean_val(i, si) > mean_val(j, sj)
      b = pairs where mean_val(i, si) > mean_val(j, sj)
              AND mean_test(i, si) > mean_test(j, sj)
      c = pairs where Wilcoxon(i,si > j,sj) is significant in BOTH val AND test
          at alpha — the concordance count: how often does val significance
          predict test significance for the same seed combination?

    Total combinations per pair = n_seeds(i) × n_seeds(j).
    """
    configs = sorted(data.keys())
    a_mat   = pd.DataFrame(0, index=configs, columns=configs, dtype=int)
    b_mat   = pd.DataFrame(0, index=configs, columns=configs, dtype=int)
    c_mat   = pd.DataFrame(0, index=configs, columns=configs, dtype=int)

    # flatten: (cname, seed, split) -> per-user Series
    arrs = {}
    for cname, cdata in data.items():
        for seed, sd in cdata.items():
            for split in ("val", "test"):
                if split in sd and col in sd[split]:
                    arrs[(cname, seed, split)] = sd[split][col].dropna()

    for ci in configs:
        for cj in configs:
            if ci == cj:
                continue
            ci_seeds = sorted({s for (c, s, sp) in arrs if c == ci and sp == "val"})
            cj_seeds = sorted({s for (c, s, sp) in arrs if c == cj and sp == "val"})
            for si, sj in _product(ci_seeds, cj_seeds):
                xi_v = arrs.get((ci, si, "val"))
                xj_v = arrs.get((cj, sj, "val"))
                if xi_v is None or xj_v is None:
                    continue
                u_v = xi_v.index.intersection(xj_v.index)
                val_higher = xi_v.loc[u_v].mean() > xj_v.loc[u_v].mean()
                if val_higher:
                    a_mat.loc[ci, cj] += 1

                xi_t = arrs.get((ci, si, "test"))
                xj_t = arrs.get((cj, sj, "test"))
                if xi_t is None or xj_t is None:
                    continue
                u_t = xi_t.index.intersection(xj_t.index)
                test_higher = xi_t.loc[u_t].mean() > xj_t.loc[u_t].mean()
                if val_higher and test_higher:
                    b_mat.loc[ci, cj] += 1

                p_v = _wilcoxon_one_sided(xi_v.loc[u_v].values, xj_v.loc[u_v].values)
                p_t = _wilcoxon_one_sided(xi_t.loc[u_t].values, xj_t.loc[u_t].values)
                if p_v < alpha and p_t < alpha:
                    c_mat.loc[ci, cj] += 1

    return {
        "n_val_higher":  a_mat,
        "n_both_higher": b_mat,
        "n_both_sig":    c_mat,
    }


# ── analysis 4: supplementary ────────────────────────────────────────────────

def analysis_rank_correlation(data: dict, col: str) -> pd.DataFrame:
    """
    Spearman rank correlation between config rankings by validation vs. test,
    computed per seed. High rho means validation reliably guides HP selection.
    """
    configs = sorted(data.keys())
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    rows = []
    for seed in all_seeds:
        val_m, test_m = [], []
        for c in configs:
            if seed not in data[c]:
                continue
            sd = data[c][seed]
            if "val" not in sd or "test" not in sd:
                continue
            if col not in sd["val"] or col not in sd["test"]:
                continue
            val_m.append(float(sd["val"][col].mean()))
            test_m.append(float(sd["test"][col].mean()))
        if len(val_m) < 3:
            continue
        rho, p = spearmanr(val_m, test_m)
        rows.append({
            "seed":         seed,
            "spearman_rho": round(float(rho), 4),
            "p_value":      float(p),
            "n_configs":    len(val_m),
        })
    return pd.DataFrame(rows)


def analysis_seed_rank_correlation(data: dict, col: str) -> pd.DataFrame:
    """
    For each pair of seeds (s_i, s_j) and each split, compute Spearman rank
    correlation between the vectors of per-config mean metrics under each seed.
    High rho means the two seeds agree on which configurations are better.
    Only unordered pairs (s_i < s_j) are stored; the matrix is symmetric.
    """
    configs = sorted(data.keys())
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    rows = []

    for split in ("val", "test"):
        seed_means: dict = {}
        for seed in all_seeds:
            means = {}
            for c in configs:
                if seed not in data[c]:
                    continue
                sd = data[c][seed]
                if split in sd and col in sd[split]:
                    means[c] = float(sd[split][col].mean())
            if len(means) >= 3:
                seed_means[seed] = means

        seeds = sorted(seed_means.keys())
        for idx_i, s_i in enumerate(seeds):
            for s_j in seeds[idx_i + 1:]:
                common = sorted(set(seed_means[s_i]) & set(seed_means[s_j]))
                if len(common) < 3:
                    continue
                vec_i = [seed_means[s_i][c] for c in common]
                vec_j = [seed_means[s_j][c] for c in common]
                rho, p = spearmanr(vec_i, vec_j)
                rows.append({
                    "seed_i":       s_i,
                    "seed_j":       s_j,
                    "split":        split,
                    "spearman_rho": round(float(rho), 4),
                    "p_value":      float(p),
                    "n_configs":    len(common),
                })

    return pd.DataFrame(rows)


def analysis_regret(data: dict, col: str) -> pd.DataFrame:
    """
    If you always pick the config with the best validation score, how far are you
    from the best possible test score (oracle)?  Absolute and relative regret.
    """
    configs = sorted(data.keys())
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    rows = []
    for seed in all_seeds:
        val_m, test_m = {}, {}
        for c in configs:
            if seed not in data[c]:
                continue
            sd = data[c][seed]
            if "val" in sd and "test" in sd and col in sd["val"]:
                val_m[c] = float(sd["val"][col].mean())
                test_m[c] = float(sd["test"][col].mean())
        if len(val_m) < 2:
            continue
        chosen  = max(val_m, key=val_m.get)
        oracle  = max(test_m.values())
        chosen_test = test_m[chosen]
        rows.append({
            "seed":                seed,
            "best_val_config":     chosen,
            "val_score":           round(val_m[chosen], 6),
            "test_score_chosen":   round(chosen_test, 6),
            "test_score_oracle":   round(oracle, 6),
            "absolute_regret":     round(oracle - chosen_test, 6),
            "relative_regret_pct": round(100 * (oracle - chosen_test) / oracle, 4)
                                   if oracle > 0 else 0.0,
        })
    return pd.DataFrame(rows)


def analysis_cross_regret(data: dict, col: str) -> pd.DataFrame:
    """
    Cross-seed regret: pick the best config by validation on seed s_sel,
    then measure regret on seed s_eval — both on validation (val→val) and
    on test (val→test).

    Rows: all ordered pairs (s_sel, s_eval), including s_sel == s_eval.
    When s_sel == s_eval, val→val regret is 0 by construction (the chosen
    config is the val oracle on that seed); val→test regret equals the
    standard single-seed oracle regret.
    """
    configs = sorted(data.keys())
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    rows = []
    for s_sel in all_seeds:
        val_sel = {}
        for c in configs:
            if s_sel not in data[c]:
                continue
            sd = data[c][s_sel]
            if "val" in sd and col in sd["val"]:
                val_sel[c] = float(sd["val"][col].mean())
        if len(val_sel) < 2:
            continue
        chosen = max(val_sel, key=val_sel.get)

        for s_eval in all_seeds:
            val_eval, test_eval = {}, {}
            for c in configs:
                if s_eval not in data[c]:
                    continue
                sd = data[c][s_eval]
                if "val" in sd and col in sd["val"]:
                    val_eval[c] = float(sd["val"][col].mean())
                if "test" in sd and col in sd["test"]:
                    test_eval[c] = float(sd["test"][col].mean())
            if chosen not in val_eval or chosen not in test_eval:
                continue
            if len(val_eval) < 2 or len(test_eval) < 2:
                continue

            val_oracle  = max(val_eval.values())
            test_oracle = max(test_eval.values())
            val_chosen  = val_eval[chosen]
            test_chosen = test_eval[chosen]

            rows.append({
                "selection_seed":        s_sel,
                "eval_seed":             s_eval,
                "chosen_config":         chosen,
                "val_score_sel":         round(val_sel[chosen], 6),
                "val_score_eval":        round(val_chosen, 6),
                "test_score_eval":       round(test_chosen, 6),
                "val_oracle":            round(val_oracle, 6),
                "test_oracle":           round(test_oracle, 6),
                "val_val_abs_regret":    round(val_oracle - val_chosen, 6),
                "val_test_abs_regret":   round(test_oracle - test_chosen, 6),
                "val_val_rel_regret_pct":  round(
                    100 * (val_oracle - val_chosen) / val_oracle, 4)
                    if val_oracle > 0 else 0.0,
                "val_test_rel_regret_pct": round(
                    100 * (test_oracle - test_chosen) / test_oracle, 4)
                    if test_oracle > 0 else 0.0,
            })
    return pd.DataFrame(rows)


def analysis_topk_overlap(data: dict, col: str, ks: list = None) -> pd.DataFrame:
    """
    For each seed and each k, compute the fraction of top-k configs by validation
    that also appear in the top-k by test.
    """
    if ks is None:
        ks = [1, 3, 5]
    configs = sorted(data.keys())
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    rows = []
    for seed in all_seeds:
        val_m, test_m = {}, {}
        for c in configs:
            if seed not in data[c]:
                continue
            sd = data[c][seed]
            if "val" in sd and "test" in sd and col in sd["val"]:
                val_m[c] = float(sd["val"][col].mean())
                test_m[c] = float(sd["test"][col].mean())
        if len(val_m) < max(ks):
            continue
        ranked_val  = sorted(val_m,  key=val_m.get,  reverse=True)
        ranked_test = sorted(test_m, key=test_m.get, reverse=True)
        row = {"seed": seed}
        for k in ks:
            top_val  = set(ranked_val[:k])
            top_test = set(ranked_test[:k])
            row[f"top{k}_overlap"] = round(len(top_val & top_test) / k, 4)
        rows.append(row)
    return pd.DataFrame(rows)


# ── analysis 7: all-pairs instance comparison ────────────────────────────────

def analysis_pairwise_comparison(data: dict, col: str, alpha: float) -> pd.DataFrame:
    """
    Unordered pairs of model instances: each pair (inst1, inst2) appears exactly once,
    in canonical order (conf1, seed1) < (conf2, seed2) — no reverse duplicates.
    Each row contains mean metric values for both instances on val and test, plus
    Wilcoxon one-sided statistics (H1: inst1 > inst2) for each split.
    Includes both same-config pairs (conf1==conf2, seed1!=seed2) and cross-config pairs.
    """
    instances: dict = {}
    for cname, cdata in data.items():
        for seed, sd in cdata.items():
            entry: dict = {}
            for split in ("val", "test"):
                if split in sd and col in sd[split]:
                    s = sd[split][col].dropna()
                    entry[f"mean_{split}"]   = float(s.mean())
                    entry[f"_series_{split}"] = s
            if "mean_val" in entry and "mean_test" in entry:
                instances[(cname, seed)] = entry

    inst_list = sorted(instances.keys())
    rows = []
    for (c1, s1) in inst_list:
        for (c2, s2) in inst_list:
            # keep only canonical direction to avoid duplicate pairs
            if (c1, s1) >= (c2, s2):
                continue
            i1, i2 = instances[(c1, s1)], instances[(c2, s2)]

            sv1, sv2 = i1["_series_val"], i2["_series_val"]
            u_v = sv1.index.intersection(sv2.index)
            stat_v, p_v = _wilcoxon_full(sv1.loc[u_v].values, sv2.loc[u_v].values)

            st1, st2 = i1["_series_test"], i2["_series_test"]
            u_t = st1.index.intersection(st2.index)
            stat_t, p_t = _wilcoxon_full(st1.loc[u_t].values, st2.loc[u_t].values)

            rows.append({
                "conf1":        c1,
                "seed1":        s1,
                "conf2":        c2,
                "seed2":        s2,
                "val_mean_c1":  round(i1["mean_val"],  6),
                "val_mean_c2":  round(i2["mean_val"],  6),
                "test_mean_c1": round(i1["mean_test"], 6),
                "test_mean_c2": round(i2["mean_test"], 6),
                "val_diff":     round(i1["mean_val"]  - i2["mean_val"],  6),
                "test_diff":    round(i1["mean_test"] - i2["mean_test"], 6),
                "W_val":        round(stat_v, 2) if not np.isnan(stat_v) else float("nan"),
                "p_val":        round(p_v,    6),
                "sig_val":      bool(p_v < alpha),
                "W_test":       round(stat_t, 2) if not np.isnan(stat_t) else float("nan"),
                "p_test":       round(p_t,    6),
                "sig_test":     bool(p_t < alpha),
            })
    return pd.DataFrame(rows)


# ── LaTeX helpers ─────────────────────────────────────────────────────────────

def _esc(s: str) -> str:
    s = str(s)
    # don't escape inside math-mode strings
    if s.startswith("$") and s.endswith("$"):
        return s
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _simple_table_to_latex(df: pd.DataFrame, caption: str, label: str,
                            index: bool = True) -> str:
    """Wrap a DataFrame as a booktabs LaTeX table."""
    rows = []
    cols = ([""] + list(df.columns)) if index else list(df.columns)
    rows.append(" & ".join(_esc(str(c)) for c in cols) + r" \\")
    rows.append(r"\midrule")
    for idx_val, row in (df.iterrows() if index else [(None, r) for _, r in df.iterrows()]):
        cells = []
        if index:
            cells.append(_esc(str(idx_val)))
        for v in row:
            if isinstance(v, float):
                if not np.isnan(v) and v == int(v) and abs(v) < 1e9:
                    cells.append(str(int(v)))
                elif not np.isnan(v):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append("--")
            elif isinstance(v, bool):
                cells.append("Yes" if v else "No")
            else:
                cells.append(_esc(str(v)))
        rows.append(" & ".join(cells) + r" \\")

    n_cols = len(df.columns) + (1 if index else 0)
    col_spec = "l" + "r" * (n_cols - 1)
    body = "\n".join(rows)
    return (
        f"\\begin{{table}}[ht]\n"
        f"\\centering\n"
        f"\\caption{{{_esc(caption)}}}\n"
        f"\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\toprule\n"
        f"{body}\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"\\end{{table}}\n"
    )


def _config_index_map(configs: list) -> dict:
    return {c: f"C{i+1}" for i, c in enumerate(configs)}


def _config_stats_legend(data: dict, col: str, configs: list, idx_map: dict) -> str:
    """
    Legend table: config index, name, per-seed val metric (mean over users),
    val mean ± std across seeds, same for test.
    """
    all_seeds = sorted({s for cdata in data.values() for s in cdata})
    n = len(all_seeds)
    # col spec: index, name, n val cols, val μ, val σ, n test cols, test μ, test σ
    col_spec = "@{}ll" + "r" * n + "rr" + "r" * n + "rr@{}"
    # span widths
    val_span  = n + 2
    test_span = n + 2
    seed_hdrs = " & ".join(f"S{s}" for s in all_seeds)

    hdr1 = (
        "Config & Name"
        f" & \\multicolumn{{{val_span}}}{{c}}{{Validation}}"
        f" & \\multicolumn{{{test_span}}}{{c}}{{Test}}"
        r" \\"
    )
    val_start  = 3
    val_end    = 2 + val_span
    test_start = val_end + 1
    test_end   = val_end + test_span
    cmidrule = (
        f"\\cmidrule(lr){{{val_start}-{val_end}}}"
        f"\\cmidrule(lr){{{test_start}-{test_end}}}"
    )
    hdr2 = (
        f" & "
        f" & {seed_hdrs} & $\\mu$ & $\\sigma$"
        f" & {seed_hdrs} & $\\mu$ & $\\sigma$"
        r" \\"
    )

    rows = []
    for c in configs:
        cdata = data[c]
        row = [idx_map[c], f"\\texttt{{{_esc(c)}}}"]

        val_vals = []
        for s in all_seeds:
            if s in cdata and "val" in cdata[s] and col in cdata[s]["val"]:
                v = float(cdata[s]["val"][col].mean())
                row.append(f"{v:.4f}")
                val_vals.append(v)
            else:
                row.append("--")
        if val_vals:
            row += [f"{np.mean(val_vals):.4f}", f"{np.std(val_vals):.4f}"]
        else:
            row += ["--", "--"]

        test_vals = []
        for s in all_seeds:
            if s in cdata and "test" in cdata[s] and col in cdata[s]["test"]:
                v = float(cdata[s]["test"][col].mean())
                row.append(f"{v:.4f}")
                test_vals.append(v)
            else:
                row.append("--")
        if test_vals:
            row += [f"{np.mean(test_vals):.4f}", f"{np.std(test_vals):.4f}"]
        else:
            row += ["--", "--"]

        rows.append(" & ".join(row) + r" \\")

    return (
        f"\\resizebox{{\\textwidth}}{{!}}{{\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\toprule\n"
        f"{hdr1}\n"
        f"{cmidrule}\n"
        f"{hdr2}\n"
        f"\\midrule\n"
        + "\n".join(rows) + "\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"}}"
    )


def _matrix_to_latex(count_df: pd.DataFrame, sig_df: pd.DataFrame,
                     caption: str, label: str, n_seeds: int,
                     legend: str = "") -> str:
    """
    Conf×conf matrix.  Each cell: count (* if significant).
    Diagonal is --.  Configs are labelled C1...Cn; legend appended below.
    """
    configs = list(count_df.index)
    idx = _config_index_map(configs)
    col_spec = "l" + "c" * len(configs)

    header = " & ".join([""] + [idx[c] for c in configs]) + r" \\"
    body_rows = []
    for ci in configs:
        cells = [f"\\textbf{{{idx[ci]}}}"]
        for cj in configs:
            if ci == cj:
                cells.append("--")
            else:
                cnt = int(count_df.loc[ci, cj])
                star = r"$^{*}$" if bool(sig_df.loc[ci, cj]) else ""
                cells.append(f"{cnt}{star}")
        body_rows.append(" & ".join(cells) + r" \\")

    n_combos = n_seeds * n_seeds
    return (
        f"\\begin{{table}}[ht]\n"
        f"\\centering\n"
        f"\\caption{{{_esc(caption)} "
        f"(cell = combinations row $>$ col out of {n_combos} ({n_seeds}$\\times${n_seeds}); "
        f"${{}}^{{*}}$ = $p < \\alpha$)}}\n"
        f"\\label{{{label}}}\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\toprule\n"
        f"{header}\n"
        f"\\midrule\n"
        + "\n".join(body_rows) + "\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"}}\n"
        f"\\medskip\n\n"
        f"{legend}\n"
        f"\\end{{table}}\n"
    )


def _cross_split_matrix_to_latex(a_mat: pd.DataFrame, b_mat: pd.DataFrame,
                                  c_mat: pd.DataFrame, caption: str,
                                  label: str, n_seeds: int,
                                  legend: str = "") -> str:
    """
    Conf×conf matrix.  Each cell: c/b/a (see analysis_cross_split_matrix).
    """
    configs = list(a_mat.index)
    idx = _config_index_map(configs)
    n_combos = n_seeds * n_seeds
    col_spec = "l" + "c" * len(configs)

    header = " & ".join([""] + [idx[c] for c in configs]) + r" \\"
    body_rows = []
    for ci in configs:
        cells = [f"\\textbf{{{idx[ci]}}}"]
        for cj in configs:
            if ci == cj:
                cells.append("--")
            else:
                cells.append(
                    f"{int(c_mat.loc[ci, cj])}/"
                    f"{int(b_mat.loc[ci, cj])}/"
                    f"{int(a_mat.loc[ci, cj])}"
                )
        body_rows.append(" & ".join(cells) + r" \\")

    return (
        f"\\begin{{table}}[ht]\n"
        f"\\centering\n"
        f"\\caption{{{_esc(caption)} "
        f"(cell = $c/b/a$ where $c$=sig.\\ in val\\,\\&\\,test, "
        f"$b$=both val\\,\\&\\,test higher, $a$=val higher; "
        f"{n_seeds} seeds, {n_combos} combinations per pair)}}\n"
        f"\\label{{{label}}}\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\toprule\n"
        f"{header}\n"
        f"\\midrule\n"
        + "\n".join(body_rows) + "\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"}}\n"
        f"\\medskip\n\n"
        f"{legend}\n"
        f"\\end{{table}}\n"
    )


def _pairwise_to_latex(df: pd.DataFrame, caption: str, label: str,
                        idx_map: dict, alpha: float, max_rows: int = 120) -> str:
    """
    LaTeX table for pairwise comparisons.  Filters to sig_val=True,
    sorts by test p-value, caps at max_rows.  Config names abbreviated via idx_map.
    """
    sub = df[df["sig_val"]].sort_values("p_test").head(max_rows)
    if sub.empty:
        return ""

    n_total   = len(df)
    n_sig_val = int(df["sig_val"].sum())

    header = (
        r"C1 & S1 & C2 & S2 & "
        r"Val(C1) & Val(C2) & Test(C1) & Test(C2) & "
        r"$W_\text{val}$ & $p_\text{val}$ & "
        r"$W_\text{test}$ & $p_\text{test}$ & Sig.test \\"
    )
    body_rows = []
    for _, row in sub.iterrows():
        c1_abbr = _esc(idx_map.get(row["conf1"], row["conf1"]))
        c2_abbr = _esc(idx_map.get(row["conf2"], row["conf2"]))
        sig_star = r"$\checkmark$" if row["sig_test"] else ""
        body_rows.append(
            f"{c1_abbr} & {int(row['seed1'])} & "
            f"{c2_abbr} & {int(row['seed2'])} & "
            f"{row['val_mean_c1']:.4f} & {row['val_mean_c2']:.4f} & "
            f"{row['test_mean_c1']:.4f} & {row['test_mean_c2']:.4f} & "
            f"{row['W_val']:.0f} & {row['p_val']:.4f} & "
            f"{row['W_test']:.0f} & {row['p_test']:.4f} & "
            f"{sig_star}" + r" \\"
        )

    shown = len(sub)
    note = (
        f"Showing {shown} of {n_sig_val} val-significant pairs "
        f"(out of {n_total:,} total), sorted by test $p$-value."
    )

    return (
        f"\\begin{{table}}[ht]\n"
        f"\\centering\n"
        f"\\caption{{{_esc(caption)}}}\n"
        f"\\label{{{label}}}\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{\n"
        f"\\begin{{tabular}}{{llllrrrrrrrrl}}\n"
        f"\\toprule\n"
        f"{header}\n"
        f"\\midrule\n"
        + "\n".join(body_rows) + "\n"
        f"\\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"}}\n"
        f"\\smallskip\n\n"
        f"\\noindent\\footnotesize {note}\n"
        f"\\end{{table}}\n"
    )


# ── per-group orchestration ───────────────────────────────────────────────────

def run_group(results_dir: Path, analysis_dir: Path,
              group: str, metrics: list, alpha: float) -> None:
    print(f"\n{'='*64}")
    print(f"  Group: {group}")
    print(f"{'='*64}")

    data = load_group(results_dir, group)
    if not data:
        print(f"  No data found.", file=sys.stderr)
        return

    configs = sorted(data.keys())
    n_seeds = max(len(cd) for cd in data.values())
    print(f"  Configs: {len(configs)}  |  Max seeds per config: {n_seeds}")

    cols = get_metric_cols(data, metrics)
    if not cols:
        print(f"  No matching metrics. Skipping.", file=sys.stderr)
        return
    print(f"  Metrics: {cols}")

    out = analysis_dir / group
    out.mkdir(parents=True, exist_ok=True)

    # ── Analysis 1: seed consistency ──────────────────────────────────────
    print("  [1/4] Seed consistency (Friedman) ...")
    sc = analysis_seed_consistency(data, cols, alpha)
    if not sc.empty:
        sc.to_csv(out / "seed_consistency.csv", index=False)
        # pivot to wide form: rows = config, cols = (split, metric)
        pivot = sc.pivot_table(index="config", columns=["split", "metric"],
                               values=["chi2_stat", "p_value", "significant"],
                               aggfunc="first")
        pivot.columns = ["_".join(c) for c in pivot.columns]
        tex = _simple_table_to_latex(
            pivot,
            caption=f"Friedman seed-consistency test — {group} ($\\alpha={alpha}$)",
            label=f"tab:seed_consistency_{group}",
        )
        (out / "seed_consistency.tex").write_text(tex)

    # ── Analysis 2 & 3 per metric ─────────────────────────────────────────
    for col in cols:
        slug = col.replace("@", "at")
        idx_map = _config_index_map(configs)
        legend = _config_stats_legend(data, col, configs, idx_map)

        print(f"  [2/4] Config comparison matrices ({col}) ...")
        mat = analysis_comparison_matrices(data, col, alpha)

        for split in ("val", "test"):
            m = mat[split]
            for direction, cnt_key, sig_key in [
                ("row_higher", "count_row_higher", "sig_row_higher"),
                ("col_higher", "count_col_higher", "sig_col_higher"),
            ]:
                stem = f"comparison_{split}_{direction}_{slug}"
                m[cnt_key].to_csv(out / f"{stem}_count.csv")
                m[sig_key].astype(int).to_csv(out / f"{stem}_sig.csv")

                direction_label = (
                    "Row config outperforms Column" if direction == "row_higher"
                    else "Column config outperforms Row"
                )
                tex = _matrix_to_latex(
                    m[cnt_key], m[sig_key],
                    caption=(
                        f"{direction_label} ({split.upper()}, metric: {col}) — {group}"
                    ),
                    label=f"tab:{stem}_{group}",
                    n_seeds=n_seeds,
                    legend=legend,
                )
                (out / f"{stem}.tex").write_text(tex)

        print(f"  [3/4] Val→test generalisation matrix ({col}) ...")
        cs = analysis_cross_split_matrix(data, col, alpha)
        for key, df in cs.items():
            df.to_csv(out / f"cross_split_{key}_{slug}.csv")

        tex = _cross_split_matrix_to_latex(
            cs["n_val_higher"], cs["n_both_higher"], cs["n_both_sig"],
            caption=f"Val$\\to$test generalisation ({col}) — {group}",
            label=f"tab:cross_split_{slug}_{group}",
            n_seeds=n_seeds,
            legend=legend,
        )
        (out / f"cross_split_{slug}.tex").write_text(tex)

        # ── Supplementary ─────────────────────────────────────────────────
        print(f"  [4/4] Supplementary analyses ({col}) ...")

        rc = analysis_rank_correlation(data, col)
        if not rc.empty:
            rc.to_csv(out / f"rank_correlation_{slug}.csv", index=False)
            tex = _simple_table_to_latex(
                rc.rename(columns={
                    "spearman_rho": r"$\rho_S$",
                    "p_value": "$p$",
                    "n_configs": "$n$",
                }),
                caption=(
                    f"Spearman rank correlation between val and test config rankings "
                    f"({col}) — {group}"
                ),
                label=f"tab:rank_corr_{slug}_{group}",
                index=False,
            )
            (out / f"rank_correlation_{slug}.tex").write_text(tex)

        src = analysis_seed_rank_correlation(data, col)
        if not src.empty:
            src.to_csv(out / f"seed_rank_correlation_{slug}.csv", index=False)

        rg = analysis_regret(data, col)
        if not rg.empty:
            rg.to_csv(out / f"regret_{slug}.csv", index=False)
            tex = _simple_table_to_latex(
                rg[["seed", "best_val_config", "val_score",
                    "test_score_chosen", "test_score_oracle",
                    "absolute_regret", "relative_regret_pct"]].rename(columns={
                    "best_val_config":     "Chosen config",
                    "val_score":           "Val score",
                    "test_score_chosen":   "Test (chosen)",
                    "test_score_oracle":   "Test (oracle)",
                    "absolute_regret":     "Abs. regret",
                    "relative_regret_pct": "Rel. regret (\\%)",
                }),
                caption=(
                    f"Oracle regret when selecting by validation ({col}) — {group}"
                ),
                label=f"tab:regret_{slug}_{group}",
                index=False,
            )
            (out / f"regret_{slug}.tex").write_text(tex)

        crg = analysis_cross_regret(data, col)
        if not crg.empty:
            crg.to_csv(out / f"cross_regret_{slug}.csv", index=False)
            summary = crg.groupby(["selection_seed", "eval_seed"]).first()[
                ["chosen_config", "val_val_rel_regret_pct", "val_test_rel_regret_pct"]
            ].rename(columns={
                "chosen_config":          "Chosen config",
                "val_val_rel_regret_pct":  "Val→Val regret (\\%)",
                "val_test_rel_regret_pct": "Val→Test regret (\\%)",
            })
            tex = _simple_table_to_latex(
                summary,
                caption=(
                    f"Cross-seed regret: config selected by val on $s_{{\\rm sel}}$, "
                    f"evaluated on $s_{{\\rm eval}}$ ({col}) — {group}"
                ),
                label=f"tab:cross_regret_{slug}_{group}",
                index=True,
            )
            (out / f"cross_regret_{slug}.tex").write_text(tex)

        topk = analysis_topk_overlap(data, col)
        if not topk.empty:
            topk.to_csv(out / f"topk_overlap_{slug}.csv", index=False)
            tex = _simple_table_to_latex(
                topk,
                caption=(
                    f"Top-$k$ val/test config-set overlap (fraction) ({col}) — {group}"
                ),
                label=f"tab:topk_{slug}_{group}",
                index=False,
            )
            (out / f"topk_overlap_{slug}.tex").write_text(tex)

        print(f"  [+]   Pairwise instance comparison ({col}) ...")
        pw = analysis_pairwise_comparison(data, col, alpha)
        if not pw.empty:
            pw.to_csv(out / f"pairwise_{slug}.csv", index=False)
            tex = _pairwise_to_latex(
                pw,
                caption=(
                    f"Instance-level pairwise comparison: "
                    f"val-significant pairs ({col}) — {group}"
                ),
                label=f"tab:pairwise_{slug}_{group}",
                idx_map=idx_map,
                alpha=alpha,
            )
            if tex:
                (out / f"pairwise_{slug}.tex").write_text(tex)

    print(f"  Saved to: {out}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Analyse RecSeed2 experiment results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results-dir",  default="results",  metavar="DIR")
    ap.add_argument("--analysis-dir", default="analysis", metavar="DIR")
    ap.add_argument(
        "--metrics", nargs="+", default=["ndcg@10"], metavar="METRIC",
        help="Metrics to analyse, e.g. ndcg@10 recall@10",
    )
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="Significance threshold for all tests")
    ap.add_argument("--model",   default=None, help="Filter to this model name")
    ap.add_argument("--dataset", default=None, help="Filter to this dataset name")
    args = ap.parse_args()

    results_dir  = Path(args.results_dir)
    analysis_dir = Path(args.analysis_dir)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        return 1

    groups = discover_groups(results_dir, args.model or "", args.dataset or "")
    if not groups:
        print(
            f"No result groups found in {results_dir} "
            f"(model={args.model}, dataset={args.dataset})"
        )
        return 0

    print(f"Found {len(groups)} group(s): {groups}")
    print(f"Metrics: {args.metrics}  |  alpha={args.alpha}")

    for group in groups:
        run_group(results_dir, analysis_dir, group, args.metrics, args.alpha)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
