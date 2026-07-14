#!/usr/bin/env python3
"""
plot.py — RecSeed2 figure generation script.

Reads from results/ (raw per-seed CSVs) and analysis/ (pre-computed CSVs)
and writes figures to figures/{group}/.

Figures produced per (group, metric):
  seed_variability           — per-config mean metric per seed, val vs test
  val_test_scatter           — val mean vs test mean per (config, seed); colour = seed
  val_test_scatter_by_config — same scatter; colour = config
  pairwise_scatter           — val_diff vs test_diff for all unordered inst pairs; colour = sig category
  pairwise_scatter_cross_config — same, restricted to conf1 != conf2 (all seed combos)
  rank_correlation           — Spearman ρ per seed (bar chart)
  regret                     — oracle regret per seed (bar chart)
  topk_overlap               — top-k val/test overlap per seed
  comparison_heatmap         — fraction of 25 combinations row > col (val + test)
  cross_split_heatmap        — fraction of combinations consistent val→test
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── data helpers ─────────────────────────────────────────────────────────────

def discover_groups(results_dir: Path, model_filter: str, dataset_filter: str) -> list:
    groups = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("_", 1)
        if len(parts) < 2:
            continue
        model   = parts[0]
        dataset = parts[1].split("_")[0]
        if model_filter   and model   != model_filter:   continue
        if dataset_filter and dataset != dataset_filter: continue
        groups.append(d.name)
    return groups


def load_seed_means(results_dir: Path, group: str, col: str) -> dict:
    """
    Returns {config_name: {seed: {'val': float, 'test': float}}}
    where each float is the mean per-user metric for that seed.
    """
    group_dir = results_dir / group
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
                df_t = pd.read_csv(f,     index_col="user_id")
                df_v = pd.read_csv(val_f, index_col="user_id")
                if col in df_t.columns and col in df_v.columns:
                    seeds[seed] = {
                        "test": float(df_t[col].mean()),
                        "val":  float(df_v[col].mean()),
                    }
            except Exception:
                continue
        if seeds:
            data[cname] = seeds
    return data


def load_csv(path: Path, index_col=0) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=index_col)


def _config_labels(configs: list) -> dict:
    """Map config names to C# labels using a consistent alphabetical sort."""
    return {c: f"C{i+1}" for i, c in enumerate(sorted(configs))}


def _save_config_labels(labels: dict, out: Path) -> None:
    """Write {"C1": config_name, ...} to config_labels.json in the figure folder."""
    ordered = {f"C{i+1}": name for i, (name, _) in
               enumerate(sorted(labels.items(), key=lambda x: int(x[1][1:])))}
    with (out / "config_labels.json").open("w") as f:
        json.dump(ordered, f, indent=2)


def _split_group_name(name: str) -> tuple:
    """'{model}_{dataset}_{confname}' -> (model, dataset)."""
    parts = name.split("_", 1)
    if len(parts) < 2:
        return name, ""
    return parts[0], parts[1].split("_")[0]


def _stylize_dataset(dataset: str) -> str:
    """'ml-1m' -> 'ML-1M', 'steam-merged' -> 'Steam', 'Amazon-All-Beauty' -> 'Amazon'."""
    low = dataset.lower()
    if low.startswith("ml-"):
        return "ML-" + dataset.split("-", 1)[1].upper()
    if low.endswith("-merged"):
        return dataset.rsplit("-", 1)[0].capitalize()
    if "-" in dataset:
        return dataset.split("-", 1)[0].capitalize()
    return dataset.capitalize()


def _add_model_dataset_title(ax, model: str, dataset: str) -> None:
    """Append the (model, dataset) this plot covers as a second title line."""
    tag = f"Model: {model}  |  Dataset: {_stylize_dataset(dataset)}"
    current = ax.get_title()
    ax.set_title(f"{current}\n{tag}" if current else tag)


_CONFIG_PREFIX_OVERRIDES = {"mfemb": "MFEmb", "mlp": "MLP"}


def _stylize_config(config: str, sep: str = "\n") -> str:
    """'hid128_l3_h4' -> 'Hid 128\\nL 3\\nH 4' (each underscore becomes `sep`).

    Each token is split into its leading letters and the remainder (a number,
    or a dims string like "128x64"): the letters are capitalised (first
    letter upper, rest unchanged) and followed by a space then the remainder,
    e.g. hid128 -> "Hid 128", l3 -> "L 3". A few known model-specific
    prefixes are special-cased (mfemb -> MFEmb, mlp -> MLP) rather than just
    capitalised, e.g. mfemb128 -> "MFEmb 128", mlp128x64 -> "MLP 128;64"
    ("x" between numbers becomes ";").
    """
    parts = []
    for token in config.split("_"):
        m = re.match(r"^([a-zA-Z]+)(.*)$", token)
        if not m:
            parts.append(token.capitalize())
            continue
        letters, rest = m.groups()
        rest = re.sub(r"(\d)x(\d)", r"\1;\2", rest)
        letters_out = _CONFIG_PREFIX_OVERRIDES.get(letters.lower(),
                                                     f"{letters[0].upper()}{letters[1:]}")
        parts.append(f"{letters_out} {rest}" if rest else letters_out)
    return sep.join(parts)


# ── figure 1: seed variability ───────────────────────────────────────────────

def fig_seed_variability(data: dict, col: str, out: Path, model: str, dataset: str,
                          ylim: tuple | None = None) -> None:
    """
    For each config, box plot of per-seed mean metric (val / test) with
    individual seed points overlaid as a jittered strip plot.

    `ylim`, if given, is applied to both subplots -- lets callers (e.g.
    plot_per_group.py) share a common y-axis range across several figures
    instead of each auto-scaling independently.
    """
    configs = sorted(data.keys())
    labels  = {c: _stylize_config(c) for c in configs}
    all_seeds = sorted({s for cd in data.values() for s in cd})
    n_cfg = len(configs)

    x = np.arange(n_cfg)
    rng = np.random.default_rng(0)

    for split, color in zip(("val", "test"), ("#2196F3", "#FF5722")):
        fig, ax = plt.subplots(figsize=(max(12, n_cfg * 0.5), 4))

        box_data = []
        for c in configs:
            vals = [data[c][s][split] for s in all_seeds if s in data[c] and split in data[c][s]]
            box_data.append(vals if vals else [np.nan])

        rgb = mcolors.to_rgb(color)
        ax.boxplot(
            box_data, positions=x, widths=0.5,
            patch_artist=True, manage_ticks=False,
            boxprops=dict(facecolor=(*rgb, 0.25), linewidth=1.2),
            medianprops=dict(color=color, linewidth=2),
            whiskerprops=dict(linewidth=1.0),
            capprops=dict(linewidth=1.0),
            flierprops=dict(marker="", linestyle="none"),
        )

        for xi, c in enumerate(configs):
            vals = [data[c][s][split] for s in all_seeds if s in data[c] and split in data[c][s]]
            if not vals:
                continue
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(xi + jitter, vals, s=18, alpha=0.7, color=color, zorder=3)

        ax.set_ylabel(col)
        ax.set_xlabel("Config")
        ax.set_xticks(x)
        ax.set_xticklabels([labels[c] for c in configs], rotation=0, fontsize=7, ha="center")
        ax.set_title(f"Per-seed mean {col} across configurations — {split.upper()}")
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        if ylim is not None:
            ax.set_ylim(ylim)

        _add_model_dataset_title(ax, model, dataset)
        fig.tight_layout()
        fig.savefig(out / f"seed_variability_{col.replace('@','at')}_{split}.pdf", bbox_inches="tight")
        plt.close(fig)


# ── figure 2: val vs test scatter ────────────────────────────────────────────

def fig_val_test_scatter(data: dict, col: str, out: Path, model: str, dataset: str,
                          lim: tuple | None = None) -> None:
    """
    Scatter: x = mean val metric, y = mean test metric.
    One point per (config, seed).  Color = seed, marker = seed index.
    Best-fit line added.

    `lim`, if given, is used as both the x- and y-axis range (and for the
    diagonal reference line) instead of the range of this call's own data --
    lets callers share a common scale across several figures.
    """
    configs   = sorted(data.keys())
    labels    = _config_labels(configs)
    all_seeds = sorted({s for cd in data.values() for s in cd})
    cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(all_seeds))

    fig, ax = plt.subplots(figsize=(7, 6))

    all_val, all_test = [], []
    for si, seed in enumerate(all_seeds):
        xs = [data[c][seed]["val"]  for c in configs if seed in data[c] and "val"  in data[c][seed]]
        ys = [data[c][seed]["test"] for c in configs if seed in data[c] and "test" in data[c][seed]]
        cs_pts = [labels[c] for c in configs if seed in data[c] and "val" in data[c][seed]]
        ax.scatter(xs, ys, s=30, color=cmap(si), alpha=0.7,
                   label=f"Seed {seed}", zorder=3)
        all_val.extend(xs)
        all_test.extend(ys)

    # best-fit line
    if len(all_val) > 1:
        z = np.polyfit(all_val, all_test, 1)
        lx = np.linspace(min(all_val), max(all_val), 200)
        ax.plot(lx, np.poly1d(z)(lx), "k--", linewidth=1, alpha=0.6, label="linear fit")

    # diagonal reference
    if lim is not None:
        lo, hi = lim
    else:
        lo = min(min(all_val), min(all_test))
        hi = max(max(all_val), max(all_test))
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8, alpha=0.4, linestyle=":")
    if lim is not None:
        ax.set_xlim(lim)
        ax.set_ylim(lim)

    ax.set_xlabel(f"Validation {col}")
    ax.set_ylabel(f"Test {col}")
    ax.set_title(f"Validation vs. test mean {col} per (config, seed)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(linewidth=0.4, alpha=0.5)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"val_test_scatter_{col.replace('@','at')}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 2b: val vs test scatter — colour by config ────────────────────────

def fig_val_test_scatter_by_config(data: dict, col: str, out: Path, model: str, dataset: str,
                                    lim: tuple | None = None) -> None:
    """
    Scatter: x = mean val metric, y = mean test metric.
    One point per (config, seed).  Color = config, marker = config index.
    Best-fit line added.

    `lim`, if given, is used as both the x- and y-axis range (and for the
    diagonal reference line) instead of the range of this call's own data.
    """
    configs   = sorted(data.keys())
    labels    = _config_labels(configs)
    all_seeds = sorted({s for cd in data.values() for s in cd})
    n_cfg = len(configs)
    cmap  = matplotlib.colormaps.get_cmap("tab20" if n_cfg > 10 else "tab10").resampled(n_cfg)

    markers = ["o", "s", "^", "D", "v", "P", "X", "h", "*", "+"]

    fig, ax = plt.subplots(figsize=(7, 6))

    all_val, all_test = [], []
    for ci, config in enumerate(configs):
        xs = [data[config][s]["val"]  for s in all_seeds if s in data[config] and "val"  in data[config][s]]
        ys = [data[config][s]["test"] for s in all_seeds if s in data[config] and "test" in data[config][s]]
        if not xs:
            continue
        marker = markers[ci % len(markers)]
        ax.scatter(xs, ys, s=45, color=cmap(ci), marker=marker, alpha=0.8,
                   label=labels[config], zorder=3)
        all_val.extend(xs)
        all_test.extend(ys)

    # best-fit line
    if len(all_val) > 1:
        z  = np.polyfit(all_val, all_test, 1)
        lx = np.linspace(min(all_val), max(all_val), 200)
        ax.plot(lx, np.poly1d(z)(lx), "k--", linewidth=1, alpha=0.6, label="linear fit")

    # diagonal reference
    if lim is not None:
        lo, hi = lim
    else:
        lo = min(min(all_val), min(all_test))
        hi = max(max(all_val), max(all_test))
    ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8, alpha=0.4, linestyle=":")
    if lim is not None:
        ax.set_xlim(lim)
        ax.set_ylim(lim)

    ax.set_xlabel(f"Validation {col}")
    ax.set_ylabel(f"Test {col}")
    ax.set_title(f"Validation vs. test mean {col} per (config, seed)")
    ncol = max(1, n_cfg // 20)
    ax.legend(fontsize=6, ncol=ncol, loc="lower right")
    ax.grid(linewidth=0.4, alpha=0.5)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"val_test_scatter_by_config_{col.replace('@','at')}.pdf",
                bbox_inches="tight")
    plt.close(fig)


# ── figure 3: rank correlation ────────────────────────────────────────────────

def fig_rank_correlation(analysis_dir: Path, group: str, col: str, out: Path,
                          model: str, dataset: str) -> None:
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"rank_correlation_{slug}.csv")
    if df is None or df.empty:
        return

    df = df.reset_index()
    seeds = df["seed"].astype(int).values
    rho   = df["spearman_rho"].values

    fig, ax = plt.subplots(figsize=(max(4, len(seeds) * 0.8), 4))
    bars = ax.bar(seeds, rho, color="#4CAF50", edgecolor="white", width=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Spearman ρ")
    ax.set_title(f"Val–test config ranking correlation ({col})")
    ax.set_xticks(seeds)
    ax.set_ylim(-1, 1.05)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    for bar, v in zip(bars, rho):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"rank_correlation_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 3b: cross-seed rank correlation heatmap ───────────────────────────

def fig_seed_rank_correlation(analysis_dir: Path, group: str, col: str, out: Path,
                               model: str, dataset: str) -> None:
    """
    Two-panel heatmap (val / test) of Spearman rho between every pair of seeds'
    per-config mean metric rankings. Diagonal = 1 (a seed always agrees with itself).
    """
    import numpy.ma as ma

    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"seed_rank_correlation_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return

    all_seeds = sorted(set(df["seed_i"].astype(int)) | set(df["seed_j"].astype(int)))
    n = len(all_seeds)
    seed_idx = {s: i for i, s in enumerate(all_seeds)}
    labels = [f"S{s}" for s in all_seeds]

    for split in ("val", "test"):
        mat = np.full((n, n), np.nan)
        np.fill_diagonal(mat, 1.0)
        for _, row in df[df["split"] == split].iterrows():
            i = seed_idx[int(row["seed_i"])]
            j = seed_idx[int(row["seed_j"])]
            mat[i, j] = row["spearman_rho"]
            mat[j, i] = row["spearman_rho"]

        fig, ax = plt.subplots(figsize=(max(4, n * 1.2), max(4, n * 0.9)))
        im = ax.imshow(ma.masked_invalid(mat), aspect="auto",
                       cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(f"Cross-seed config ranking consistency — {split.upper()} ({col})")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(n):
            for j in range(n):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}",
                            ha="center", va="center", fontsize=7,
                            color="black" if abs(mat[i, j]) < 0.7 else "white")

        _add_model_dataset_title(ax, model, dataset)
        fig.tight_layout()
        fig.savefig(out / f"seed_rank_correlation_{slug}_{split}.pdf", bbox_inches="tight")
        plt.close(fig)


# ── figure 4: oracle regret ───────────────────────────────────────────────────

def fig_regret(analysis_dir: Path, group: str, col: str, out: Path,
               model: str, dataset: str, ylim: tuple | None = None) -> None:
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"regret_{slug}.csv")
    if df is None or df.empty:
        return

    df = df.reset_index()
    seeds  = df["seed"].astype(int).values
    regret = df["relative_regret_pct"].values

    fig, ax = plt.subplots(figsize=(max(4, len(seeds) * 0.8), 4))
    bars = ax.bar(seeds, regret, color="#F44336", edgecolor="white", width=0.6)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Relative regret (%)")
    ax.set_title(f"Oracle regret when selecting by validation ({col})")
    ax.set_xticks(seeds)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    if ylim is not None:
        ax.set_ylim(ylim)
    for bar, v in zip(bars, regret):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"regret_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 5b: cross-seed regret ─────────────────────────────────────────────

def fig_cross_regret(analysis_dir: Path, group: str, col: str, out: Path,
                      model: str, dataset: str, vmax: float | None = None) -> None:
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"cross_regret_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return

    all_seeds = sorted(df["selection_seed"].unique())
    n_seeds   = len(all_seeds)
    seed_idx  = {s: i for i, s in enumerate(all_seeds)}

    # Build (n_seeds x n_seeds) matrices for val→val and val→test regret
    mat_vv = np.full((n_seeds, n_seeds), np.nan)
    mat_vt = np.full((n_seeds, n_seeds), np.nan)
    for _, row in df.iterrows():
        i = seed_idx[row["selection_seed"]]
        j = seed_idx[row["eval_seed"]]
        mat_vv[i, j] = row["val_val_rel_regret_pct"]
        mat_vt[i, j] = row["val_test_rel_regret_pct"]

    import numpy.ma as ma
    labels = [f"S{s}" for s in all_seeds]

    for mat, title, fname_suffix in zip(
        [mat_vv, mat_vt],
        ["Val→Val regret (%)", "Val→Test regret (%)"],
        ["valval", "valtest"],
    ):
        fig, ax = plt.subplots(figsize=(max(5, n_seeds * 0.9), max(4, n_seeds * 0.9)))
        local_max = vmax if vmax is not None else (
            mat[~np.isnan(mat)].max() if np.any(~np.isnan(mat)) else 1.0)
        im = ax.imshow(ma.masked_invalid(mat), aspect="auto",
                       cmap="YlOrRd", vmin=0, vmax=local_max)
        ax.set_xticks(range(n_seeds)); ax.set_xticklabels(labels)
        ax.set_yticks(range(n_seeds)); ax.set_yticklabels(labels)
        ax.set_xlabel("Eval seed ($s_{\\rm eval}$)")
        ax.set_ylabel("Selection seed ($s_{\\rm sel}$)")
        ax.set_title(f"{title} — {col}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for i in range(n_seeds):
            for j in range(n_seeds):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i,j]:.1f}",
                            ha="center", va="center", fontsize=8,
                            color="black" if mat[i, j] < local_max * 0.7 else "white")

        _add_model_dataset_title(ax, model, dataset)
        fig.tight_layout()
        fig.savefig(out / f"cross_regret_{slug}_{fname_suffix}.pdf", bbox_inches="tight")
        plt.close(fig)


# ── figure 5d: top-k overlap ─────────────────────────────────────────────────

def fig_topk_overlap(analysis_dir: Path, group: str, col: str, out: Path,
                      model: str, dataset: str) -> None:
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"topk_overlap_{slug}.csv")
    if df is None or df.empty:
        return

    df = df.reset_index()
    seeds = df["seed"].astype(int).values
    ks    = [c for c in df.columns if c.startswith("top") and c.endswith("_overlap")]
    k_labels = [c.replace("top", "k=").replace("_overlap", "") for c in ks]

    x     = np.arange(len(seeds))
    width = 0.8 / len(ks)
    cmap  = matplotlib.colormaps.get_cmap("Set2").resampled(len(ks))

    fig, ax = plt.subplots(figsize=(max(5, len(seeds) * 0.9), 4))
    for i, (k_col, k_lbl) in enumerate(zip(ks, k_labels)):
        offset = (i - len(ks) / 2 + 0.5) * width
        ax.bar(x + offset, df[k_col].values, width=width * 0.9,
               color=cmap(i), label=k_lbl, edgecolor="white")

    ax.set_xlabel("Seed")
    ax.set_ylabel("Overlap fraction")
    ax.set_title(f"Top-k config-set overlap: val vs. test ({col})")
    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"topk_overlap_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 6: comparison heatmap ─────────────────────────────────────────────

def fig_comparison_heatmap(analysis_dir: Path, group: str,
                           col: str, n_seeds: int, out: Path,
                           model: str, dataset: str) -> None:
    """
    Two-panel heatmap (val / test) of fraction of combinations row > col.
    """
    slug     = col.replace("@", "at")
    n_combos = n_seeds * n_seeds

    for split in ("val", "test"):
        path = analysis_dir / group / f"comparison_{split}_row_higher_{slug}_count.csv"
        df = load_csv(path)
        if df is None:
            continue
        configs = sorted(df.index.tolist())
        df      = df.loc[configs, configs]
        labels  = [_config_labels(configs)[c] for c in configs]
        mat     = df.values.astype(float) / n_combos
        np.fill_diagonal(mat, np.nan)

        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_xticks(range(len(configs)))
        ax.set_yticks(range(len(configs)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_title(
            f"Config comparison heatmap — {split.upper()} — {col}\n"
            f"(row > col, fraction of {n_combos} combinations)"
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        _add_model_dataset_title(ax, model, dataset)
        fig.tight_layout()
        fig.savefig(out / f"comparison_heatmap_{slug}_{split}.pdf", bbox_inches="tight")
        plt.close(fig)


# ── figure 7: val→test consistency heatmap ───────────────────────────────────

def fig_cross_split_heatmap(analysis_dir: Path, group: str,
                            col: str, out: Path, model: str, dataset: str) -> None:
    """
    Heatmap of P(test agrees | val row > col) = n_both_higher / n_val_higher.
    """
    slug = col.replace("@", "at")
    a_df = load_csv(analysis_dir / group / f"cross_split_n_val_higher_{slug}.csv")
    b_df = load_csv(analysis_dir / group / f"cross_split_n_both_higher_{slug}.csv")
    if a_df is None or b_df is None:
        return

    configs = sorted(a_df.index.tolist())
    a_df    = a_df.loc[configs, configs]
    b_df    = b_df.loc[configs, configs]
    labels  = [_config_labels(configs)[c] for c in configs]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(a_df.values > 0, b_df.values / a_df.values, np.nan).astype(float)
    np.fill_diagonal(ratio, np.nan)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(ratio, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(configs)))
    ax.set_yticks(range(len(configs)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_title(
        f"Val→test consistency: P(test row>col | val row>col)\n"
        f"({col})"
    )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"cross_split_consistency_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 8: seed variability summary (std across configs) ──────────────────

def fig_std_summary(data: dict, col: str, out: Path, model: str, dataset: str,
                     ylim: tuple | None = None) -> None:
    """
    For each config, std of per-seed mean metric (val and test).
    Shows which configurations are most/least sensitive to seed choice.
    """
    configs   = sorted(data.keys())
    labels    = _config_labels(configs)
    all_seeds = sorted({s for cd in data.values() for s in cd})

    val_stds  = []
    test_stds = []
    for c in configs:
        v_vals = [data[c][s]["val"]  for s in all_seeds if s in data[c] and "val"  in data[c][s]]
        t_vals = [data[c][s]["test"] for s in all_seeds if s in data[c] and "test" in data[c][s]]
        val_stds.append(np.std(v_vals)  if len(v_vals) > 1 else 0.0)
        test_stds.append(np.std(t_vals) if len(t_vals) > 1 else 0.0)

    x      = np.arange(len(configs))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(configs) * 0.5), 4))
    ax.bar(x - width / 2, val_stds,  width, label="Validation", color="#2196F3", alpha=0.8)
    ax.bar(x + width / 2, test_stds, width, label="Test",       color="#FF5722", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in configs], rotation=90, fontsize=7)
    ax.set_xlabel("Config")
    ax.set_ylabel(f"Std of per-seed mean {col}")
    ax.set_title(f"Seed sensitivity per configuration ({col})")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    if ylim is not None:
        ax.set_ylim(ylim)

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"seed_std_summary_{col.replace('@','at')}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 9: pairwise instance scatter ──────────────────────────────────────

def fig_pairwise_scatter(analysis_dir: Path, group: str, col: str, out: Path,
                          model: str, dataset: str, lim: tuple | None = None) -> None:
    """
    Scatter of val_diff vs test_diff for all ordered (inst1, inst2) pairs.
    Colour by significance category: both sig (green), val-only (blue),
    test-only (orange), neither (grey).
    """
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"pairwise_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return

    both_sig  =  df["sig_val"] &  df["sig_test"]
    val_only  =  df["sig_val"] & ~df["sig_test"]
    test_only = ~df["sig_val"] &  df["sig_test"]
    neither   = ~df["sig_val"] & ~df["sig_test"]

    fig, ax = plt.subplots(figsize=(8, 7))
    for mask, color, label, alpha_pt, zo in [
        (neither,   "#CCCCCC", "neither sig",       0.12, 1),
        (test_only, "#FF9800", "test sig only",      0.45, 2),
        (val_only,  "#2196F3", "val sig only",       0.45, 3),
        (both_sig,  "#4CAF50", "both sig",           0.65, 4),
    ]:
        sub = df[mask]
        if sub.empty:
            continue
        ax.scatter(sub["val_diff"], sub["test_diff"],
                   s=7, color=color, alpha=alpha_pt, label=label, zorder=zo)

    ax.axhline(0, color="black", linewidth=0.7, alpha=0.5)
    ax.axvline(0, color="black", linewidth=0.7, alpha=0.5)
    if lim is not None:
        ax.set_xlim(lim)
        ax.set_ylim(lim)
    ax.set_xlabel(f"Val diff: mean({col}) C1·S1 − C2·S2")
    ax.set_ylabel(f"Test diff: mean({col}) C1·S1 − C2·S2")
    ax.set_title(f"Per-instance pairwise: val vs. test metric difference ({col})")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(linewidth=0.3, alpha=0.4)

    ax.text(0.02, 0.98,
            f"Both sig:  {int(both_sig.sum()):,}\n"
            f"Val only:  {int(val_only.sum()):,}\n"
            f"Test only: {int(test_only.sum()):,}\n"
            f"Neither:   {int(neither.sum()):,}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"pairwise_scatter_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 10: pairwise scatter — cross-config pairs only ────────────────────

def fig_pairwise_scatter_cross_config(analysis_dir: Path, group: str,
                                      col: str, out: Path, model: str, dataset: str,
                                      lim: tuple | None = None) -> None:
    """
    Same layout as fig_pairwise_scatter but restricted to conf1 != conf2.
    Plots all seed combinations for each cross-config pair.
    """
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"pairwise_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return

    df = df[df["conf1"] != df["conf2"]].copy()
    if df.empty:
        return

    both_sig  =  df["sig_val"] &  df["sig_test"]
    val_only  =  df["sig_val"] & ~df["sig_test"]
    test_only = ~df["sig_val"] &  df["sig_test"]
    neither   = ~df["sig_val"] & ~df["sig_test"]

    fig, ax = plt.subplots(figsize=(8, 7))
    for mask, color, label, alpha_pt, zo in [
        (neither,   "#CCCCCC", "neither sig",       0.15, 1),
        (test_only, "#FF9800", "test sig only",      0.45, 2),
        (val_only,  "#2196F3", "val sig only",       0.45, 3),
        (both_sig,  "#4CAF50", "both sig",           0.65, 4),
    ]:
        sub = df[mask]
        if sub.empty:
            continue
        ax.scatter(sub["val_diff"], sub["test_diff"],
                   s=7, color=color, alpha=alpha_pt, label=label, zorder=zo)

    ax.axhline(0, color="black", linewidth=0.7, alpha=0.5)
    ax.axvline(0, color="black", linewidth=0.7, alpha=0.5)
    if lim is not None:
        ax.set_xlim(lim)
        ax.set_ylim(lim)
    ax.set_xlabel(f"Val diff: mean({col}) C1·S1 − C2·S2")
    ax.set_ylabel(f"Test diff: mean({col}) C1·S1 − C2·S2")
    ax.set_title(
        f"Cross-config pairwise: val vs. test metric difference ({col})\n"
        f"(conf1 ≠ conf2, all seed combinations)"
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(linewidth=0.3, alpha=0.4)

    n_config_pairs = df[["conf1", "conf2"]].drop_duplicates().shape[0]
    ax.text(0.02, 0.98,
            f"Config pairs: {n_config_pairs:,}\n"
            f"Both sig:  {int(both_sig.sum()):,}\n"
            f"Val only:  {int(val_only.sum()):,}\n"
            f"Test only: {int(test_only.sum()):,}\n"
            f"Neither:   {int(neither.sum()):,}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"pairwise_scatter_cross_config_{slug}.pdf", bbox_inches="tight")
    plt.close(fig)


# ── figure 11/12: p-value scatter (all pairs / cross-config) ─────────────────

def _fig_pairwise_pvalue_impl(df: pd.DataFrame, col: str, alpha: float,
                               out: Path, fname: str, title_extra: str,
                               model: str, dataset: str,
                               lim: tuple | None = None) -> None:
    """
    Scatter of log10(p_val) vs log10(p_test) for each instance pair.
    Includes alpha threshold lines, diagonal reference, and a fitted line
    on the log-transformed p-values (adjusted for the relationship between splits).

    `lim`, if given, overrides the (log10-space) axis range derived from
    this call's own data.
    """
    sub = df[["p_val", "p_test", "sig_val", "sig_test"]].dropna()
    if sub.empty:
        return

    lp_val  = np.log10(sub["p_val"].clip(lower=1e-10).values)
    lp_test = np.log10(sub["p_test"].clip(lower=1e-10).values)
    both_sig  =  sub["sig_val"].values &  sub["sig_test"].values
    val_only  =  sub["sig_val"].values & ~sub["sig_test"].values
    test_only = ~sub["sig_val"].values &  sub["sig_test"].values
    neither   = ~sub["sig_val"].values & ~sub["sig_test"].values

    fig, ax = plt.subplots(figsize=(7, 7))

    for mask, color, label, alpha_pt, zo in [
        (neither,   "#CCCCCC", "neither sig",   0.12, 1),
        (test_only, "#FF9800", "test sig only",  0.45, 2),
        (val_only,  "#2196F3", "val sig only",   0.45, 3),
        (both_sig,  "#4CAF50", "both sig",       0.65, 4),
    ]:
        ax.scatter(lp_val[mask], lp_test[mask],
                   s=7, color=color, alpha=alpha_pt, label=label, zorder=zo)

    # diagonal y = x
    if lim is not None:
        lim_lo, lim_hi = lim
    else:
        lim_lo = min(lp_val.min(), lp_test.min()) - 0.2
        lim_hi = max(lp_val.max(), lp_test.max()) + 0.2
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
            color="grey", linewidth=0.9, linestyle=":", alpha=0.6, label="$y=x$")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)

    # alpha threshold lines
    la = np.log10(alpha)
    ax.axvline(la, color="black", linewidth=0.8, linestyle="--", alpha=0.5,
               label=f"$\\alpha={alpha}$")
    ax.axhline(la, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    # fitted line on log p-values (OLS: log10(p_test) ~ log10(p_val))
    if len(lp_val) > 1:
        coeffs = np.polyfit(lp_val, lp_test, 1)
        lx = np.linspace(lp_val.min(), lp_val.max(), 200)
        ax.plot(lx, np.poly1d(coeffs)(lx),
                color="#C62828", linewidth=1.3, linestyle="-",
                label=f"fit: slope={coeffs[0]:.2f}", zorder=5)

    ax.set_xlabel(f"$\\log_{{10}}(p_\\text{{val}})$ — Wilcoxon C1·S1>C2·S2 on validation")
    ax.set_ylabel(f"$\\log_{{10}}(p_\\text{{test}})$ — Wilcoxon C1·S1>C2·S2 on test")
    title_line2 = f"\n{title_extra}" if title_extra else ""
    ax.set_title(f"P-value scatter: validation vs. test ({col}){title_line2}")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(linewidth=0.3, alpha=0.4)

    ax.text(0.98, 0.02,
            f"Both sig:  {int(both_sig.sum()):,}\n"
            f"Val only:  {int(val_only.sum()):,}\n"
            f"Test only: {int(test_only.sum()):,}\n"
            f"Neither:   {int(neither.sum()):,}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def fig_pairwise_pvalue_scatter(analysis_dir: Path, group: str,
                                 col: str, alpha: float, out: Path,
                                 model: str, dataset: str,
                                 lim: tuple | None = None) -> None:
    """P-value scatter for all unordered pairs."""
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"pairwise_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return
    _fig_pairwise_pvalue_impl(df, col, alpha, out,
                               f"pairwise_pvalue_scatter_{slug}.pdf", "",
                               model, dataset, lim=lim)


def fig_pairwise_pvalue_scatter_cross_config(analysis_dir: Path, group: str,
                                              col: str, alpha: float, out: Path,
                                              model: str, dataset: str,
                                              lim: tuple | None = None) -> None:
    """P-value scatter restricted to conf1 != conf2."""
    slug = col.replace("@", "at")
    df = load_csv(analysis_dir / group / f"pairwise_{slug}.csv", index_col=None)
    if df is None or df.empty:
        return
    df = df[df["conf1"] != df["conf2"]]
    if df.empty:
        return
    _fig_pairwise_pvalue_impl(df, col, alpha, out,
                               f"pairwise_pvalue_scatter_cross_config_{slug}.pdf",
                               "conf1 ≠ conf2, all seed combinations",
                               model, dataset, lim=lim)


# ── orchestration ─────────────────────────────────────────────────────────────

def run_group(results_dir: Path, analysis_dir: Path, figures_dir: Path,
              group: str, metrics: list, alpha: float = 0.05) -> None:
    print(f"\n{'='*60}")
    print(f"  Figures: {group}")
    print(f"{'='*60}")

    model, dataset = _split_group_name(group)
    out = figures_dir / group
    out.mkdir(parents=True, exist_ok=True)

    labels_saved = False
    for col in metrics:
        print(f"  Metric: {col}")
        data = load_seed_means(results_dir, group, col)
        if not data:
            print(f"    No data, skipping.")
            continue
        n_seeds = max(len(cd) for cd in data.values())

        if not labels_saved:
            _save_config_labels(_config_labels(list(data.keys())), out)
            labels_saved = True

        print(f"    seed_variability ...")
        fig_seed_variability(data, col, out, model, dataset)

        print(f"    val_test_scatter ...")
        fig_val_test_scatter(data, col, out, model, dataset)

        print(f"    val_test_scatter_by_config ...")
        fig_val_test_scatter_by_config(data, col, out, model, dataset)

        print(f"    rank_correlation ...")
        fig_rank_correlation(analysis_dir, group, col, out, model, dataset)

        print(f"    seed_rank_correlation ...")
        fig_seed_rank_correlation(analysis_dir, group, col, out, model, dataset)

        print(f"    regret ...")
        fig_regret(analysis_dir, group, col, out, model, dataset)

        print(f"    cross_regret ...")
        fig_cross_regret(analysis_dir, group, col, out, model, dataset)

        print(f"    topk_overlap ...")
        fig_topk_overlap(analysis_dir, group, col, out, model, dataset)

        print(f"    comparison_heatmap ...")
        fig_comparison_heatmap(analysis_dir, group, col, n_seeds, out, model, dataset)

        print(f"    cross_split_consistency ...")
        fig_cross_split_heatmap(analysis_dir, group, col, out, model, dataset)

        print(f"    seed_std_summary ...")
        fig_std_summary(data, col, out, model, dataset)

        print(f"    pairwise_scatter ...")
        fig_pairwise_scatter(analysis_dir, group, col, out, model, dataset)

        print(f"    pairwise_scatter_cross_config ...")
        fig_pairwise_scatter_cross_config(analysis_dir, group, col, out, model, dataset)

        print(f"    pairwise_pvalue_scatter ...")
        fig_pairwise_pvalue_scatter(analysis_dir, group, col, alpha, out, model, dataset)

        print(f"    pairwise_pvalue_scatter_cross_config ...")
        fig_pairwise_pvalue_scatter_cross_config(analysis_dir, group, col, alpha, out, model, dataset)

    print(f"  Saved to: {out}/")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate figures for RecSeed2 analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--results-dir",  default="results",  metavar="DIR")
    ap.add_argument("--analysis-dir", default="analysis", metavar="DIR")
    ap.add_argument("--figures-dir",  default="figures",  metavar="DIR")
    ap.add_argument("--metrics", nargs="+",
                    default=["ndcg@10", "recall@10", "mrr@10", "hit@10", "precision@10"])
    ap.add_argument("--alpha",   type=float, default=0.05,
                    help="Significance threshold used when drawing threshold lines")
    ap.add_argument("--model",   default=None)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    results_dir  = Path(args.results_dir)
    analysis_dir = Path(args.analysis_dir)
    figures_dir  = Path(args.figures_dir)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
        return 1

    groups = discover_groups(results_dir, args.model or "", args.dataset or "")
    if not groups:
        print("No result groups found.")
        return 0

    print(f"Found {len(groups)} group(s): {groups}")
    for group in groups:
        run_group(results_dir, analysis_dir, figures_dir, group, args.metrics, args.alpha)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
