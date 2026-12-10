#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/21_build_list_agreement_overview.py — cross-seed
recommendation-list agreement for every (model, dataset) pair, as one compact figure and one
LaTeX table (the paper's fig:list_agreement and tab:list_agreement).

Replaces the three hand-picked per-pair bar charts of 10_build_agreement_figures.py with a
single overview. Reads only the precomputed sim_analysis/{group}/ outputs (test split, top-k
with k from config.yaml):

  summary_test.csv       per config: mean/std/min/max over the 45 seed pairs of the
                         user-averaged Jaccard@k and AO@k; pct_always (share of the exposed
                         items recommended under every seed)
  global_stats_test.csv  Kruskal-Wallis test of whether agreement differs across configs
  pairwise_test.csv      per (config, seed_a, seed_b): user-averaged Jaccard@k and AO@k; averaged
                         over configs to give one value per seed pair (45 for 10 seeds)

The random baselines in config_stats_test.csv are deliberately not used: their catalogue size
N differs between models on the same dataset, so a "x random" ratio would mislead.

Output (ecir_paper/rq1_generality/output/list_agreement_overview/):
  list_agreement_overview.pdf  one panel per dataset, one row per model, each panel with its
                               own x range fitted to its data (agreement levels differ by an
                               order of magnitude across datasets); for each model-dataset
                               pair, one small dot per seed pair (its agreement averaged over
                               configurations; Jaccard: circle, AO: diamond) and the black-edged
                               marker for their mean; the spread over configurations is in the
                               table
  rq1_list_agreement.tex       tabular body: |C|, Jaccard and AO (mean over configs, [min, max]
                               over configs), % items exposed under every seed, Kruskal-Wallis p
  list_agreement_pairs.csv     the numbers behind both, one row per pair

The paper uses the first two as paper/figures/rq1_generality/list_agreement_overview.pdf and
paper/tables/rq1_list_agreement.tex (copy them over after a rebuild).

Usage:
    python3 21_build_list_agreement_overview.py
    python3 21_build_list_agreement_overview.py --config ../../config_test.yaml   # 1 group
    python3 21_build_list_agreement_overview.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402

MODEL_ORDER = ["BPR", "NeuMF", "BERT4Rec", "SASRec"]
DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
SPLIT = "test"

# Validated categorical pair (dataviz validate_palette.py, light surface: CVD dE >= 26);
# marker shape is the secondary encoding, so the figure also reads in grayscale.
C_JAC = "#3B6FC4"
C_AO = "#D9822B"
FONT = 7
FIG_W = 4.85  # inches, ~ LNCS text width, so FONT is the printed size


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _ordered(values, preferred: list) -> list:
    return sorted(set(values), key=lambda v: (preferred.index(v) if v in preferred
                                              else len(preferred), v))


def _load_pair(sim_dir: Path, model: str, dataset: str, protocol: str) -> dict:
    import pandas as pd
    g = sim_dir / cfgmod.group_name(model, dataset, protocol)
    summ = pd.read_csv(g / f"summary_{SPLIT}.csv")
    glob = pd.read_csv(g / f"global_stats_{SPLIT}.csv").iloc[0]
    pw = pd.read_csv(g / f"pairwise_{SPLIT}.csv")
    per_pair = pw.groupby(["seed_a", "seed_b"])[["mean_jaccard", "mean_ao"]].mean()
    return {
        "model": model,
        "dataset": dataset,
        "n_configs": len(summ),
        "jac_mean": summ["mean_jaccard_mean"].mean(),
        "jac_min": summ["mean_jaccard_mean"].min(),
        "jac_max": summ["mean_jaccard_mean"].max(),
        "n_seed_pairs": len(per_pair),
        "jac_seed_std": summ["mean_jaccard_std"].mean(),
        "ao_mean": summ["mean_ao_mean"].mean(),
        "ao_min": summ["mean_ao_mean"].min(),
        "ao_max": summ["mean_ao_mean"].max(),
        "pct_always": summ["pct_always"].mean(),
        "kw_jac_p": glob["jaccard_p"],
        "kw_ao_p": glob["ao_p"],
        "_jac_pairs": per_pair["mean_jaccard"].to_numpy(),
        "_ao_pairs": per_pair["mean_ao"].to_numpy(),
    }


def _build_figure(pairs: list, models: list, datasets: list, k: int, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    by = {(p["model"], p["dataset"]): p for p in pairs}
    fig, axes = plt.subplots(1, len(datasets), figsize=(FIG_W, 0.55 + 0.3 * len(models)),
                             sharey=True, squeeze=False, gridspec_kw={"wspace": 0.2})
    axes = axes[0]
    off = 0.14  # vertical offset of the two measures within a model row
    rng = np.random.default_rng(0)  # vertical jitter of the seed-pair dots only
    for ax, ds in zip(axes, datasets):
        present = [m for m in models if (m, ds) in by]
        for yi, model in enumerate(models):
            if (model, ds) not in by:
                continue
            p = by[(model, ds)]
            y = len(models) - 1 - yi
            for vals, mean, dy, color, marker, ms in (
                (p["_jac_pairs"], p["jac_mean"], +off, C_JAC, "o", 3.4),
                (p["_ao_pairs"], p["ao_mean"], -off, C_AO, "D", 3.0),
            ):
                jitter = rng.uniform(-0.05, 0.05, len(vals))
                ax.scatter(vals, y + dy + jitter, s=3, marker=marker, facecolor=color,
                           edgecolor="none", alpha=0.45, zorder=2)
                ax.plot(mean, y + dy, ls="", marker=marker, ms=ms, mfc=color, mec="#222222",
                        mew=0.7, zorder=3)
        # Per-panel x range fitted to the data, padded and snapped to the 0.05 grid; the
        # panels therefore do not share an x scale (stated in the paper's caption).
        vals = np.concatenate([np.r_[by[(m, ds)]["_jac_pairs"], by[(m, ds)]["_ao_pairs"]]
                               for m in present])
        pad = max(0.04 * (vals.max() - vals.min()), 0.01)
        lo = max(0.0, np.floor((vals.min() - pad) / 0.05) * 0.05)
        hi = min(1.0, np.ceil((vals.max() + pad) / 0.05) * 0.05)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".")))
        ax.tick_params(axis="x", labelsize=FONT)
        ax.set_title(_stylize_dataset(ds), fontsize=FONT + 0.5, pad=2)
        ax.set_ylim(-0.5, len(models) - 0.5)
        ax.grid(axis="x", color="#dddddd", lw=0.4, zorder=0)
        ax.tick_params(length=1.5, pad=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(0.5)
            ax.spines[s].set_color("#555555")
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models[::-1], fontsize=FONT)
    axes[len(axes) // 2].set_xlabel(f"Agreement between two seeds' top-{k} lists",
                                    fontsize=FONT, labelpad=1.5)
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=3.6, color=C_JAC, label=f"Jaccard@{k}"),
        plt.Line2D([], [], ls="", marker="D", ms=3.2, color=C_AO, label=f"AO@{k}"),
        plt.Line2D([], [], ls="", marker="o", ms=1.8, color="#888888", alpha=0.6,
                   label="seed pair"),
        plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec="#222222", mew=0.7,
                   label="mean"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
               fontsize=FONT, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _build_table(pairs: list, models: list, datasets: list, k: int, out: Path) -> None:
    lines = [
        r"\begin{tabular}{llrccrc}",
        r"\toprule",
        rf"Dataset & Model & $|C|$ & Jaccard@{k} & AO@{k} & Always (\%) & KW $p$ \\",
        r"\midrule",
    ]
    for di, ds in enumerate(datasets):
        rows = sorted((p for p in pairs if p["dataset"] == ds),
                      key=lambda r: models.index(r["model"]))
        for ri, p in enumerate(rows):
            lead = (rf"\multirow{{{len(rows)}}}{{*}}{{{_stylize_dataset(ds)}}}"
                    if ri == 0 else "")
            lines.append(
                f"{lead} & {p['model']} & {p['n_configs']} & "
                f"{p['jac_mean']:.3f} {{\\scriptsize[{p['jac_min']:.2f}, {p['jac_max']:.2f}]}} & "
                f"{p['ao_mean']:.3f} {{\\scriptsize[{p['ao_min']:.2f}, {p['ao_max']:.2f}]}} & "
                f"{p['pct_always']:.1f} & {_p(p['kw_jac_p'])} \\\\"
            )
        if di < len(datasets) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    out.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"21_build_list_agreement_overview.py: no groups found for coverage "
                         f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "list_agreement_overview")
    fig_out = out_dir / "list_agreement_overview.pdf"
    tab_out = out_dir / "rq1_list_agreement.tex"
    csv_out = out_dir / "list_agreement_pairs.csv"
    if skip.already_done(fig_out, tab_out, csv_out, force=args.force):
        print(f"21_build_list_agreement_overview.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
    import pandas as pd

    sim_dir = cfg.paths["sim_analysis_dir"]
    k = cfg.k
    models = _ordered((m for m, _d, _p in groups), MODEL_ORDER)
    datasets = _ordered((d for _m, d, _p in groups), DATASET_ORDER)
    pairs = [_load_pair(sim_dir, m, d, proto)
             for d in datasets for m in models for (gm, gd, proto) in groups
             if (gm, gd) == (m, d)]

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{c: v for c, v in p.items() if not c.startswith("_")} for p in pairs]) \
        .to_csv(csv_out, index=False)
    _build_figure(pairs, models, datasets, k, fig_out)
    _build_table(pairs, models, datasets, k, tab_out)
    for f in (fig_out, tab_out, csv_out):
        print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
