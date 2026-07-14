#!/usr/bin/env python3
"""
sim_plot.py — Figures for the cross-seed recommendation agreement analysis.

Reads CSVs from sim_analysis/{group}/ (produced by sim_analysis.py) and
writes PDFs to figures_sim/{group}/.

Four figure types per (group, split):
  agreement_bars_{split}.pdf      Mean Jaccard & AO per config, sorted, with
                                  std error bars — overview of stability by config.
  perf_vs_agreement_{split}.pdf   Scatter of mean performance vs mean Jaccard/AO
                                  across configs (one panel per metric) — shows
                                  the performance-stability trade-off.
  item_exposure_{split}.pdf       Stacked bar: items grouped by how many seeds
                                  recommend them (1 .. n_seeds) — stability of
                                  the item exposure distribution.
  seed_heatmap_{split}.pdf        Seeds × seeds heatmap of mean pairwise Jaccard
                                  averaged across all configs.

Usage (inside the container, after sim_analysis.py has run):
    python sim_plot.py
    python sim_plot.py --model BPR --dataset ml-100k
    python sim_plot.py --sim-dir sim_analysis --figures-dir figures_sim
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:
        return None


def _short_label(config: str, max_len: int = 18) -> str:
    return config if len(config) <= max_len else config[:max_len - 1] + "…"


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


# ---------------------------------------------------------------------------
# Figure 1 — agreement bar chart
# ---------------------------------------------------------------------------

def fig_agreement_bars(summary: pd.DataFrame, split: str, out: Path,
                        model: str, dataset: str) -> None:
    """Horizontal bar chart of mean Jaccard and AO per config, sorted by Jaccard."""
    df = summary.dropna(subset=["mean_jaccard_mean", "mean_ao_mean"]).copy()
    if df.empty:
        return
    df = df.sort_values("mean_jaccard_mean")

    labels = [_stylize_config(c, sep=" ") for c in df["config"]]
    x = np.arange(len(df))
    width = 0.38

    jacc_std = df["mean_jaccard_std"].fillna(0).values
    ao_std   = df["mean_ao_std"].fillna(0).values

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.35)))
    bars_j = ax.barh(x - width / 2, df["mean_jaccard_mean"], width,
                     xerr=jacc_std, label="Jaccard@k",
                     color="#4878CF", ecolor="#2a4a8a", capsize=3)
    bars_a = ax.barh(x + width / 2, df["mean_ao_mean"], width,
                     xerr=ao_std, label="AO@k",
                     color="#6ACC65", ecolor="#3a7a3a", capsize=3)

    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Mean agreement across seed pairs (± std)")
    ax.set_title(f"Cross-seed recommendation agreement — {split}")
    ax.set_xlim(0, 1)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.legend(loc="lower right")
    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"agreement_bars_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — performance vs agreement scatter
# ---------------------------------------------------------------------------

def fig_perf_vs_agreement(summary: pd.DataFrame, perf_corr: pd.DataFrame,
                           split: str, out: Path) -> None:
    """One panel per performance metric: scatter of mean perf vs Jaccard & AO."""
    # perf values are embedded in summary if perf_corr is available
    # We need a per-config perf mean — read from the config_stats CSV which
    # doesn't have perf values; instead we pull from the pairwise CSV's
    # config column joined against a separately-passed perf dict.
    # Since we don't have per-config perf in summary, skip silently.
    # (The caller passes a pre-joined df.)
    if perf_corr is None or perf_corr.empty:
        return

    metrics = list(perf_corr["metric"].unique())
    n = len(metrics)
    if n == 0:
        return

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5 * ncols, 4 * nrows),
                              squeeze=False)

    # The scatter data lives in summary (which has mean_jaccard_mean/mean_ao_mean)
    # merged with per-config perf means (passed via perf_corr which holds rho only).
    # We need the raw per-config perf means — they must be passed separately.
    # This function is called with a pre-merged df; skip if absent.
    if "perf_mean" not in perf_corr.columns:
        plt.close(fig)
        return

    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols][idx % ncols]
        sub = perf_corr[perf_corr["metric"] == metric]
        if sub.empty:
            ax.set_visible(False)
            continue
        ax.scatter(sub["perf_mean"], sub["jaccard_mean"],
                   color="#4878CF", label="Jaccard", s=40, alpha=0.8)
        ax.scatter(sub["perf_mean"], sub["ao_mean"],
                   color="#6ACC65", label="AO", s=40, alpha=0.8, marker="^")
        ax.set_xlabel(metric)
        ax.set_ylabel("Mean agreement")
        rho_j = sub["jaccard_rho"].iloc[0] if "jaccard_rho" in sub else float("nan")
        rho_a = sub["ao_rho"].iloc[0]      if "ao_rho"     in sub else float("nan")
        ax.set_title(f"{metric}\nρ_J={rho_j:.2f}  ρ_AO={rho_a:.2f}", fontsize=9)
        ax.legend(fontsize=8)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(f"Performance vs cross-seed agreement — {split}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"perf_vs_agreement_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_perf_vs_agreement_from_files(summary: pd.DataFrame, sim_dir: Path,
                                      group: str, split: str, out: Path,
                                      results_dir: Path, model: str, dataset: str) -> None:
    """Load per-config perf means from metrics CSVs and draw scatter."""
    perf_corr = _load(sim_dir / group / f"perf_corr_{split}.csv")
    if perf_corr is None or perf_corr.empty:
        return

    metrics = list(perf_corr["metric"].unique())
    configs = summary["config"].tolist()

    # Load per-config perf means from results/
    group_dir = results_dir / group
    config_perf: dict = {}
    for config in configs:
        config_dir = group_dir / config
        prefix  = "metrics_val_" if split == "val" else "metrics_"
        exclude = "metrics_val_"
        import re
        seed_dfs = []
        for f in sorted(config_dir.glob("*.csv")):
            if not f.name.startswith(prefix):
                continue
            if split != "val" and f.name.startswith(exclude):
                continue
            if re.search(r"_seed_\d+\.csv$", f.name):
                seed_dfs.append(pd.read_csv(f))
        if not seed_dfs:
            continue
        combined = pd.concat(seed_dfs, ignore_index=True)
        metric_cols = [c for c in combined.columns if c != "user_id"]
        user_means  = combined.groupby("user_id")[metric_cols].mean()
        config_perf[config] = {col: float(user_means[col].mean()) for col in metric_cols}

    if not config_perf:
        return

    ncols = min(3, len(metrics))
    nrows = (len(metrics) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5 * ncols, 4 * nrows),
                              squeeze=False)

    agg = summary.set_index("config")[["mean_jaccard_mean", "mean_ao_mean"]]

    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols][idx % ncols]
        xs, jacc_ys, ao_ys = [], [], []
        for config in configs:
            if config not in config_perf or metric not in config_perf[config]:
                continue
            if config not in agg.index:
                continue
            xs.append(config_perf[config][metric])
            jacc_ys.append(agg.loc[config, "mean_jaccard_mean"])
            ao_ys.append(agg.loc[config, "mean_ao_mean"])
        if not xs:
            ax.set_visible(False)
            continue
        ax.scatter(xs, jacc_ys, color="#4878CF", label="Jaccard", s=40, alpha=0.8)
        ax.scatter(xs, ao_ys,   color="#6ACC65", label="AO",      s=40, alpha=0.8, marker="^")

        row = perf_corr[perf_corr["metric"] == metric]
        rho_j = float(row["jaccard_rho"].iloc[0]) if not row.empty else float("nan")
        rho_a = float(row["ao_rho"].iloc[0])      if not row.empty else float("nan")
        p_j   = float(row["jaccard_p"].iloc[0])   if not row.empty else float("nan")
        ax.set_xlabel(metric, fontsize=9)
        ax.set_ylabel("Mean agreement", fontsize=9)
        ax.set_title(f"{metric}\nρ_J={rho_j:.2f} (p={p_j:.3f})  ρ_AO={rho_a:.2f}", fontsize=8)
        ax.legend(fontsize=7)

    for idx in range(len(metrics), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"Performance vs cross-seed agreement — {split}\n"
        f"Model: {model}  |  Dataset: {_stylize_dataset(dataset)}",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"perf_vs_agreement_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — item exposure stacked bar
# ---------------------------------------------------------------------------

def fig_item_exposure(item_stab: pd.DataFrame, split: str, out: Path,
                       model: str, dataset: str) -> None:
    """Stacked bar: for each config, # items with exposure count 1..n_seeds."""
    if item_stab is None or item_stab.empty:
        return

    n_seeds = int(item_stab["n_seeds"].max())
    configs = item_stab["config"].unique().tolist()

    counts = np.zeros((len(configs), n_seeds), dtype=int)
    for ci, config in enumerate(configs):
        sub = item_stab[item_stab["config"] == config]
        for ec in range(1, n_seeds + 1):
            counts[ci, ec - 1] = int((sub["exposure_count"] == ec).sum())

    cmap   = matplotlib.colormaps.get_cmap("RdYlGn").resampled(n_seeds)
    colors = [cmap(i / max(n_seeds - 1, 1)) for i in range(n_seeds)]
    labels = [_short_label(c) for c in configs]
    x      = np.arange(len(configs))

    fig, ax = plt.subplots(figsize=(max(8, len(configs) * 0.5), 5))
    bottom = np.zeros(len(configs))
    for ec in range(n_seeds):
        ax.bar(x, counts[:, ec], bottom=bottom,
               color=colors[ec], label=f"in {ec+1}/{n_seeds} seeds",
               edgecolor="white", linewidth=0.3)
        bottom += counts[:, ec]

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("# items")
    ax.set_title(f"Item exposure stability — {split}\n"
                 f"(green = always recommended, red = seen in only 1 seed)")
    ax.legend(loc="upper right", fontsize=8)
    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"item_exposure_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — seed × seed Jaccard heatmap
# ---------------------------------------------------------------------------

def fig_seed_heatmap(pairwise: pd.DataFrame, split: str, out: Path,
                      model: str, dataset: str) -> None:
    """Seeds × seeds heatmap of mean pairwise Jaccard averaged across configs."""
    if pairwise is None or pairwise.empty:
        return

    seeds = sorted(set(pairwise["seed_a"].tolist() + pairwise["seed_b"].tolist()))
    n = len(seeds)
    if n < 2:
        return

    mat = np.full((n, n), np.nan)
    agg = pairwise.groupby(["seed_a", "seed_b"])["mean_jaccard"].mean()
    for (sa, sb), val in agg.items():
        i, j = seeds.index(sa), seeds.index(sb)
        mat[i, j] = val
        mat[j, i] = val
    np.fill_diagonal(mat, 1.0)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_xticklabels([f"seed {s}" for s in seeds], fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels([f"seed {s}" for s in seeds], fontsize=8)
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        fontsize=8, color="black" if mat[i, j] < 0.7 else "white")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Mean pairwise Jaccard across seed pairs\n(averaged over all configs) — {split}")
    _add_model_dataset_title(ax, model, dataset)
    fig.tight_layout()
    fig.savefig(out / f"seed_heatmap_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-group orchestration
# ---------------------------------------------------------------------------

def plot_group(sim_dir: Path, results_dir: Path, figures_dir: Path, group: str) -> None:
    model, dataset = _split_group_name(group)
    out = figures_dir / group
    out.mkdir(parents=True, exist_ok=True)

    for split in ("test", "val"):
        print(f"    [{split}]", end=" ", flush=True)
        summary   = _load(sim_dir / group / f"summary_{split}.csv")
        pairwise  = _load(sim_dir / group / f"pairwise_{split}.csv")
        item_stab = _load(sim_dir / group / f"item_stability_{split}.csv")

        if summary is None:
            print("no summary CSV, skipping.")
            continue

        fig_agreement_bars(summary, split, out, model, dataset)
        print("bars", end=" ", flush=True)

        fig_perf_vs_agreement_from_files(summary, sim_dir, group, split, out, results_dir, model, dataset)
        print("perf_scatter", end=" ", flush=True)

        fig_item_exposure(item_stab, split, out, model, dataset)
        print("exposure", end=" ", flush=True)

        fig_seed_heatmap(pairwise, split, out, model, dataset)
        print("heatmap")

    print(f"    Saved to: {out}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate figures for sim_analysis.py outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--sim-dir",      default="sim_analysis",  metavar="DIR")
    ap.add_argument("--results-dir",  default="results",       metavar="DIR")
    ap.add_argument("--figures-dir",  default="figures_sim",   metavar="DIR")
    ap.add_argument("--model",        default=None)
    ap.add_argument("--dataset",      default=None)
    args = ap.parse_args()

    sim_dir     = Path(args.sim_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)

    if not sim_dir.exists():
        print(f"Error: sim_analysis directory not found: {sim_dir}", file=sys.stderr)
        return 1

    groups = [
        d.name for d in sorted(sim_dir.iterdir())
        if d.is_dir()
        and (not args.model   or d.name.lower().startswith(args.model.lower() + "_"))
        and (not args.dataset or f"_{args.dataset}_" in d.name or d.name.endswith(f"_{args.dataset}"))
    ]
    if not groups:
        print("No groups found in sim_analysis directory.")
        return 0

    print(f"Found {len(groups)} group(s).")
    for group in groups:
        print(f"\n{'='*60}")
        print(f"  Figures: {group}")
        print(f"{'='*60}")
        plot_group(sim_dir, results_dir, figures_dir, group)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
