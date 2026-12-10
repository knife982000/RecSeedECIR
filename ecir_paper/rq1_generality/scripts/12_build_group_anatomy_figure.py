#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/12_build_group_anatomy_figure.py — the paper's worked example
of seed-dependent selection for ONE (model, dataset) group, as one print-sized figure with two
panels:

  (a) per-seed validation and test nDCG@10 of every configuration of the grid (the same
      Val/Test box-and-line design as ecir_paper/rq1_generality/scripts/08_build_val_test_seed_
      figure.py, redrawn at LNCS \\textwidth with legible fonts). The number above each pair is
      how many of the 10 seeds select that configuration on validation.
  (b) the group's 10x10 val->test relative regret matrix (rows: seed used for selection,
      columns: seed used for evaluation), diagonal outlined.

Reads 11_build_config_seed_means.py's outputs (full-precision per-user means), so panel (a),
the win counts, and panel (b) all use the same selection rule as the cross-regret test.
The paper shows BERT4Rec on ML-1M (every run on one GPU type, configuration ICC 0.96, see
17_build_rq1_inference.py and 18_build_hardware_check.py); all text is at least 7 pt at the
LNCS text width. Test boxes are hatched so that they differ from validation boxes in grayscale.

Output (ecir_paper/rq1_generality/output/group_anatomy/):
  anatomy_{model}_{dataset}.pdf        combined two-panel figure
  anatomy_{model}_{dataset}_{a,b}.pdf  the same panels as separate files (no panel tags, same
                                       height and vertical margins), for subcaption
With --all, the figures are built for all 12 (model, dataset) groups, including those that the
paper does not show.

Usage:
    python3 12_build_group_anatomy_figure.py                         # BERT4Rec / ml-1m
    python3 12_build_group_anatomy_figure.py --model NeuMF --dataset ml-1m
    python3 12_build_group_anatomy_figure.py --all                   # all 12 groups
    python3 12_build_group_anatomy_figure.py --force
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global IN_DIR, OUT_DIR
    IN_DIR = cfg.out_dir("rq1") / "seed_means"
    OUT_DIR = cfg.out_dir("rq1") / "group_anatomy"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8
VAL_COLOR, TEST_COLOR = "#e07b39", "#3f7cac"
X_LABELS = {"BPR": "Embedding size", "NeuMF": "MF embedding size / first MLP layer",
            "SASRec": "Hidden size / layers;heads", "BERT4Rec": "Hidden size / layers;heads"}


def _config_label(config: str, model: str) -> str:
    """Two-line tick label. NeuMF's MLP tower is fully determined by its first layer
    ([64,32], [128,64], [256,128]), so only that number is shown to keep labels short."""
    nums = re.findall(r"\d+", config)
    if len(nums) <= 1:
        return nums[0] if nums else config
    if model == "NeuMF":
        return f"{nums[0]}\n{nums[1]}"
    return f"{nums[0]}\n{';'.join(nums[1:])}"


def _config_sort_key(config: str) -> tuple:
    return tuple(int(n) for n in re.findall(r"\d+", config))


def _rank_jitter(values, spread: float):
    import numpy as np
    n = len(values)
    if n <= 1:
        return np.zeros(n)
    ranks = np.empty(n, dtype=int)
    ranks[np.argsort(values)] = np.arange(n)
    return np.linspace(-spread, spread, n)[ranks]


PANEL_H_IN = 1.9                        # both panel files have the combined figure's height
PANEL_BOTTOM_IN, PANEL_TOP_IN = 0.475, 0.25  # identical margins keep the axes aligned
PANEL_A_W_IN, PANEL_B_W_IN = 2.98, 1.82      # together they fill the 4.8 in LNCS text width


def _rcparams(plt) -> None:
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})


def _legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=VAL_COLOR, alpha=0.45, label="Validation"),
            Patch(facecolor=TEST_COLOR, alpha=0.45, label="Test")]


def _draw_boxes(ax, model: str, dataset: str, means: list, regret: list) -> None:
    """Panel (a): per-seed validation/test NDCG@10 per configuration, validation win counts."""
    import matplotlib.ticker
    configs = sorted({r["config"] for r in means}, key=_config_sort_key)
    per = {c: {int(r["seed"]): (float(r["val"]), float(r["test"]))
               for r in means if r["config"] == c} for c in configs}
    wins = Counter(r["chosen_config"] for r in regret if r["sel_seed"] == r["eval_seed"])
    print(f"12_build_group_anatomy_figure.py: {model}/{dataset} win counts: {dict(wins)}")
    x, gap, width = 0.0, 1.0, 1.25
    xticks, xlabels = [], []
    top = max(max(v, t) for c in configs for v, t in per[c].values())
    for c in configs:
        seeds = sorted(per[c])
        vals = [per[c][s][0] for s in seeds]
        tests = [per[c][s][1] for s in seeds]
        xv = x + _rank_jitter(vals, 0.2)
        xt = x + width + _rank_jitter(tests, 0.2)
        for i in range(len(seeds)):
            ax.plot([xv[i], xt[i]], [vals[i], tests[i]], color="0", alpha=0.55, lw=0.1)
                    #zorder=1)#0.55
        bp = ax.boxplot([vals, tests], positions=[x, x + width], widths=1.5, patch_artist=True,
                        showfliers=False, zorder=2)
        for patch, color, hatch in zip(bp["boxes"], (VAL_COLOR, TEST_COLOR), (None, None)):
            patch.set(facecolor=color, alpha=0.35, edgecolor="black", linewidth=0.1, hatch=hatch)
        for line in bp["medians"]:
            line.set(color="black", linewidth=0.2)
        for line in bp["whiskers"] + bp["caps"]:
            line.set(color="0.25", linewidth=0.2)
        ax.scatter(xv, vals, s=.5, color=VAL_COLOR, zorder=3, linewidths=0)
        ax.scatter(xt, tests, s=.5, color=TEST_COLOR, zorder=3, linewidths=0)
        #ax.text(x + width / 2, top * 1.001, str(wins.get(c, 0)), ha="center", va="bottom",
        #        fontsize=7, fontweight="bold" if wins.get(c, 0) else "normal",
        #        color="black" if wins.get(c, 0) else "0.6")
        xticks.append(x + width / 2)
        xlabels.append(_config_label(c, model))
        x += width + gap + 0.3
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel(X_LABELS.get(model, "Configuration"), labelpad=1.5, size=5)
    ax.set_ylabel("NDCG@10", labelpad=1.5, size=5)
    ax.tick_params(length=2, pad=1.5, labelsize=5)
    ax.grid(axis="y", linewidth=0.35, alpha=0.6)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.08)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # matplotlib's own decimal choice (no offset), so that Steam (~0.06) and Amazon (~0.003)
    # get enough digits to keep the tick labels distinct
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useOffset=False))


def _draw_heatmap(hax, cax, regret: list) -> None:
    """Panel (b): relative regret matrix, selection seed x evaluation seed, diagonal outlined."""
    import numpy as np
    from matplotlib.patches import Rectangle
    seeds = sorted({int(r["sel_seed"]) for r in regret})
    M = np.full((len(seeds), len(seeds)), np.nan)
    for r in regret:
        M[seeds.index(int(r["sel_seed"])), seeds.index(int(r["eval_seed"]))] = \
            float(r["regret_rel_pct"])
    im = hax.imshow(M, cmap="YlOrRd", vmin=0, aspect="equal")
    for i in range(len(seeds)):
        hax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black",
                                linewidth=0.5))
    hax.set_xticks(range(0, len(seeds), 3))
    hax.set_yticks(range(0, len(seeds), 3))
    hax.set_xticklabels(seeds[::3], fontsize=7)
    hax.set_yticklabels(seeds[::3], fontsize=7)
    hax.tick_params(length=1.5, pad=1)
    hax.set_xlabel("Evaluation seed $s_t$", labelpad=1.5)
    hax.set_ylabel("Selection seed $s_v$", labelpad=1.5)
    cb = hax.figure.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)


def _build(model: str, dataset: str, means: list, regret: list, out_path: Path) -> None:
    """Combined two-panel figure (the version with (a)/(b) tags drawn in the figure)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _rcparams(plt)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 1.9))
    ax = fig.add_axes((0.105, 0.25, 0.525, 0.62))
    _draw_boxes(ax, model, dataset, means, regret)
    fig.legend(handles=_legend_handles(), loc="upper left", bbox_to_anchor=(0.16, 1.0),
               frameon=False, ncol=2, handlelength=1.2, columnspacing=1.0, fontsize=5)
    fig.text(0.005, 0.965, "(a)", fontsize=7.5, fontweight="bold", va="top")
    hax = fig.add_axes((0.70, 0.25, 0.215, 0.62))
    cax = fig.add_axes((0.925, 0.25, 0.013, 0.62))
    _draw_heatmap(hax, cax, regret)
    fig.text(0.645, 0.965, "(b)", fontsize=7.5, fontweight="bold", va="top")
    fig.text(0.968, 0.56, "Relative regret (%)", rotation=90, fontsize=7, va="center",
             ha="left")
    fig.savefig(out_path)
    plt.close(fig)


def _build_panels(model: str, dataset: str, means: list, regret: list, out_dir: Path) -> list:
    """The two panels as separate files, without (a)/(b) tags, for subfigure/subcaption.
    Both have the same height and the same bottom/top margins in inches, so the axes line up
    when placed side by side at their natural widths (2.98 in + 1.82 in)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _rcparams(plt)
    h = PANEL_H_IN
    ax_bottom = PANEL_BOTTOM_IN / h
    ax_height = (h - PANEL_BOTTOM_IN - PANEL_TOP_IN) / h

    w = PANEL_A_W_IN
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0.46 / w, ax_bottom, (w - 0.46 - 0.05) / w, ax_height))
    _draw_boxes(ax, model, dataset, means, regret)
    fig.legend(handles=_legend_handles(), loc="upper center", bbox_to_anchor=(0.55, 1.0),
               frameon=False, ncol=2, handlelength=1.2, columnspacing=1.0, fontsize=5)
    path_a = out_dir / f"anatomy_{model}_{dataset}_a.pdf"
    fig.savefig(path_a)
    plt.close(fig)

    w = PANEL_B_W_IN
    fig = plt.figure(figsize=(w, h))
    hax = fig.add_axes((0.40 / w, ax_bottom, 1.03 / w, ax_height))
    cax = fig.add_axes((1.47 / w, ax_bottom, 0.062 / w, ax_height))
    _draw_heatmap(hax, cax, regret)
    fig.text(1.76 / w, ax_bottom + ax_height / 2, "Relative regret (%)", rotation=90,
             fontsize=7, va="center", ha="center")
    path_b = out_dir / f"anatomy_{model}_{dataset}_b.pdf"
    fig.savefig(path_b)
    plt.close(fig)
    return [path_a, path_b]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--model", default="BERT4Rec")
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--all", action="store_true",
                    help="build the figure for every (model, dataset) group in coverage")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    protocol = cfg.coverage["protocol"]
    if args.all:
        targets = [(m, d) for (m, d, _p) in cfgmod.discover_groups(cfg)]
    else:
        targets = [(args.model, args.dataset)]
    pyenv.ensure(["numpy", "matplotlib"], cfg)
    with open(IN_DIR / "config_seed_means.csv") as f:
        all_means = list(csv.DictReader(f))
    with open(IN_DIR / "regret_matrix.csv") as f:
        all_regret = list(csv.DictReader(f))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for model, dataset in targets:
        group = cfgmod.group_name(model, dataset, protocol)
        out_path = OUT_DIR / f"anatomy_{model}_{dataset}.pdf"
        panel_paths = [OUT_DIR / f"anatomy_{model}_{dataset}_{n}.pdf" for n in ("a", "b")]
        if skip.already_done(out_path, *panel_paths, force=args.force):
            print(f"12_build_group_anatomy_figure.py: already computed, skipping ({out_path})")
            continue
        means = [r for r in all_means if r["group"] == group]
        regret = [r for r in all_regret if r["group"] == group]
        if not means or not regret:
            raise SystemExit(f"12_build_group_anatomy_figure.py: no rows for {group}; "
                             f"run 11_build_config_seed_means.py first")
        _build(model, dataset, means, regret, out_path)
        print(f"wrote {out_path}")
        for path in _build_panels(model, dataset, means, regret, OUT_DIR):
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
