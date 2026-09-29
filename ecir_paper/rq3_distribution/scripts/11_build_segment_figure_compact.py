#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/11_build_segment_figure_compact.py — print-sized, single-figure
version of ecir_paper/rq3_distribution/scripts/07_build_segment_crossregret_figure.py
(segment_crossregret_grouped.pdf) and 10_build_segment_trend_figure.py
(segment_trend_grouped.pdf), stacked as two rows sharing one legend, for the LNCS paper:

  row 1  relative val->test regret (%) per user segment, same-seed (solid) vs. cross-seed
         (hatched) selection: mean over evaluation seeds, +-1 SD whisker. Source:
         ecir_paper/rq3_distribution/output/segment_crossregret/segment_crossregret_per_seed.csv
  row 2  cross-seed list agreement per user segment, Jaccard@10 (filled) and AO@10 (open):
         mean over the 45 seed pairs, +-1 SD whisker. Drawn as points on a zoomed axis, not as
         bars, because the segment differences are small in absolute terms (about 0.01) and a
         bar with a non-zero baseline would misstate them. Source:
         ecir_paper/rq3_distribution/output/segment_trend_tests/h2_jaccard_paired.csv and
         h3_ao_paired.csv

Nothing is recomputed; each dataset keeps its own y-scale (Amazon's relative regret is an order
of magnitude larger than ML-1M's and Steam's, see 07's docstring).

Output (ecir_paper/rq3_distribution/output/segment_figure/):
  segment_regret_stability.pdf

Usage:
    python3 11_build_segment_figure_compact.py
    python3 11_build_segment_figure_compact.py --force
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global OUT_DIR
    OUT_DIR = cfg.out_dir("rq3") / "segment_figure"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8
SEG_COLORS = {"niche": "#D9534F", "diverse": "#5BC0DE", "blockbuster_focused": "#5CB85C"}
DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
MODEL_SHORT = {"BPR": "BPR", "NeuMF": "NeuMF", "SASRec": "SASRec", "BERT4Rec": "B4Rec"}


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _build(cfg, out_path: Path) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 5.7, "ytick.labelsize": 6.2, "legend.fontsize": 6.3,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6, "hatch.linewidth": 0.5})
    segs = list(cfg.segments.keys())
    rq3 = cfg.paths["rq3_out_dir"]

    regret = defaultdict(lambda: {"diag": [], "offdiag": []})
    with open(rq3 / "segment_crossregret" / "segment_crossregret_per_seed.csv") as f:
        for r in csv.DictReader(f):
            if r["segment"] in segs:
                key = (r["model"], r["dataset"], r["segment"])
                regret[key]["diag"].append(float(r["diag_rel_pct"]))
                regret[key]["offdiag"].append(float(r["offdiag_rel_pct"]))
    stab = {}
    for name, fname in (("jaccard", "h2_jaccard_paired.csv"), ("ao", "h3_ao_paired.csv")):
        vals = defaultdict(list)
        with open(rq3 / "segment_trend_tests" / fname) as f:
            for r in csv.DictReader(f):
                for s in segs:
                    vals[(r["model"], r["dataset"], s)].append(float(r[s]))
        stab[name] = vals

    fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH_IN, 3.05),
                             gridspec_kw={"height_ratios": [1.0, 1.0]})
    n_seg = len(segs)
    bw = 0.8 / (2 * n_seg)
    for j, dataset in enumerate(DATASET_ORDER):
        ax = axes[0][j]
        x = np.arange(len(MODEL_ORDER))
        for si, seg in enumerate(segs):
            for ci, (cond, hatch, alpha) in enumerate((("diag", None, 0.9),
                                                       ("offdiag", "//////", 0.45))):
                off = ((si * 2 + ci) - (2 * n_seg - 1) / 2) * bw
                means = [np.mean(regret[(m, dataset, seg)][cond]) for m in MODEL_ORDER]
                sds = [np.std(regret[(m, dataset, seg)][cond], ddof=1) for m in MODEL_ORDER]
                ax.bar(x + off, means, width=bw * 0.9, color=SEG_COLORS[seg], alpha=alpha,
                       hatch=hatch, edgecolor="0.15", linewidth=0.25, zorder=2)
                ax.errorbar(x + off, means, yerr=sds, fmt="none", ecolor="0.2",
                            elinewidth=0.45, capsize=0, zorder=3)
        ax.set_ylim(bottom=0)
        ax.set_title(_stylize_dataset(dataset), pad=2)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])

        ax = axes[1][j]
        for si, seg in enumerate(segs):
            for mi, (metric, face) in enumerate((("jaccard", True), ("ao", False))):
                off = ((si * 2 + mi) - (2 * n_seg - 1) / 2) * bw
                vals = [stab[metric][(m, dataset, seg)] for m in MODEL_ORDER]
                means = np.array([np.mean(v) for v in vals])
                sds = np.array([np.std(v, ddof=1) for v in vals])
                ax.errorbar(x + off, means, yerr=sds, fmt="o" if face else "o", ms=2.4,
                            mfc=SEG_COLORS[seg] if face else "white", mec=SEG_COLORS[seg],
                            mew=0.8, ecolor=SEG_COLORS[seg], elinewidth=0.5, capsize=0,
                            linestyle="none", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
    for ax in axes.ravel():
        ax.tick_params(length=2, pad=1.5)
        ax.grid(axis="y", linewidth=0.35, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("Relative regret (%)")
    axes[1][0].set_ylabel("Cross-seed agreement")

    handles = [Patch(facecolor=SEG_COLORS[s], edgecolor="none", label=cfg.segments[s])
               for s in segs]
    handles += [Patch(facecolor="0.55", edgecolor="0.15", linewidth=0.3, label="same seed"),
                Patch(facecolor="0.85", edgecolor="0.15", linewidth=0.3, hatch="//////",
                      label="cross seed"),
                Line2D([], [], marker="o", color="0.35", linestyle="none", ms=3,
                       label="Jaccard@10"),
                Line2D([], [], marker="o", mfc="white", mec="0.35", linestyle="none", ms=3,
                       label="AO@10")]
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.3, handletextpad=0.35,
               columnspacing=0.8)
    fig.tight_layout(pad=0.25, h_pad=0.6, w_pad=0.5, rect=(0, 0, 1, 0.94))
    fig.text(0.005, 0.925, "(a)", fontsize=7, fontweight="bold")
    fig.text(0.005, 0.455, "(b)", fontsize=7, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    out_path = OUT_DIR / "segment_regret_stability.pdf"
    if skip.already_done(out_path, force=args.force):
        print(f"11_build_segment_figure_compact.py: already computed, skipping ({out_path})")
        return 0
    pyenv.ensure(["numpy", "matplotlib"], cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _build(cfg, out_path)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
