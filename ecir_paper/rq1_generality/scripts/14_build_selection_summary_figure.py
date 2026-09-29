#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/14_build_selection_summary_figure.py — one print-sized figure
that summarises RQ1 for all 12 (model, dataset) groups at once, replacing the per-group
cross-regret heatmaps and agreement bar charts (ecir_paper/rq1_generality/scripts/03 and 10),
which do not fit the page budget. One row per group, three panels sharing the rows:

  (a) winner consistency: share of the 10 seeds that select the most frequent configuration
      on validation (bar), annotated with "#distinct winners / grid size";
  (b) relative val->test regret (%, symlog axis): same seed (diagonal), cross seed
      (off-diagonal mean) and selection on the mean validation score of the nine other seeds
      (13_build_multiseed_selection.py); stars mark groups whose own Holm-adjusted
      same-vs-cross Wilcoxon test is significant (ecir_paper cross_test/summary.csv);
  (c) cross-seed top-10 list agreement: Jaccard@10 and AO@10 averaged over seed pairs
      (sim_analysis/{group}/summary_test.csv), mean over configurations with the min-max range
      over configurations as a whisker.

Winners in (a) are the full-precision validation winners of 11_build_config_seed_means.py
(regret_matrix.csv, sel_seed == eval_seed), i.e. the same selection rule as the regret test.

Output (ecir_paper/rq1_generality/output/selection_summary/):
  selection_summary.pdf     combined three-panel figure
  selection_summary_{a,b,c}.pdf
                            the same panels as separate files (no panel tags, same height and
                            vertical margins, so the rows align when placed with subcaption)
  selection_summary.csv   the numbers drawn in the figure, one row per group

Usage:
    python3 14_build_selection_summary_figure.py
    python3 14_build_selection_summary_figure.py --force
"""

from __future__ import annotations

import argparse
import csv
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
    global RQ1_OUT, OUT_DIR
    RQ1_OUT = cfg.out_dir("rq1")
    OUT_DIR = RQ1_OUT / "selection_summary"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8
DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _read(path: Path) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


def _collect(cfg) -> list:
    import numpy as np
    regret = _read(RQ1_OUT / "seed_means" / "regret_matrix.csv")
    means = _read(RQ1_OUT / "seed_means" / "config_seed_means.csv")
    multi = {r["group"]: r for r in _read(RQ1_OUT / "multiseed_selection" / "multiseed_summary.csv")}
    cross = {r["group"]: r for r in _read(cfg.out_dir("rq1", "cross_test", "summary.csv"))}
    protocol = cfg.coverage["protocol"]
    rows = []
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            group = cfgmod.group_name(model, dataset, protocol)
            winners = [r["chosen_config"] for r in regret
                       if r["group"] == group and r["sel_seed"] == r["eval_seed"]]
            if not winners:
                continue
            counts = Counter(winners)
            n_configs = len({r["config"] for r in means if r["group"] == group})
            sim = _read(cfg.paths["sim_analysis_dir"] / group / "summary_test.csv")
            jac = np.array([float(r["mean_jaccard_mean"]) for r in sim])
            ao = np.array([float(r["mean_ao_mean"]) for r in sim])
            p_holm = cross[group]["p_wilcoxon_rel_pct_holm"]
            rows.append({
                "group": group, "model": model, "dataset": dataset,
                "n_configs": n_configs, "n_distinct_winners": len(counts),
                "mode_share_pct": 100.0 * counts.most_common(1)[0][1] / len(winners),
                "same_seed_rel_pct": float(multi[group]["same_seed"]),
                "cross_seed_rel_pct": float(multi[group]["m1"]),
                "nine_seed_rel_pct": float(multi[group]["m9"]),
                "p_holm_same_vs_cross": float(p_holm) if p_holm else float("nan"),
                "jaccard_mean": float(jac.mean()), "jaccard_min": float(jac.min()),
                "jaccard_max": float(jac.max()), "ao_mean": float(ao.mean()),
                "ao_min": float(ao.min()), "ao_max": float(ao.max()),
            })
    return rows


PANEL_H_IN = 2.45                       # every panel file has the combined figure's height
PANEL_BOTTOM_IN, PANEL_TOP_IN = 0.40, 0.42  # identical margins keep the rows aligned across files
PANEL_SPECS = {                          # name -> (figure width, left margin, right margin) in in
    "a": (1.95, 0.72, 0.30),
    "b": (1.60, 0.08, 0.10),
    "c": (1.50, 0.08, 0.17),
}


def _rcparams(plt) -> None:
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})


def _row_positions(rows: list):
    import numpy as np
    n = len(rows)
    block = np.array([DATASET_ORDER.index(r["dataset"]) for r in rows])
    return np.arange(n)[::-1].astype(float) + (2 - block) * 0.6


def _draw_a(ax, rows: list, y) -> None:
    import numpy as np
    share = np.array([r["mode_share_pct"] for r in rows])
    ax.barh(y, share, height=0.62, color="#8da0cb", edgecolor="none")
    for yi, r in zip(y, rows):
        ax.text(104, yi, f"{r['n_distinct_winners']}/{r['n_configs']}", va="center",
                ha="left", fontsize=5.8)
    ax.set_xlim(0, 138)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Mode share of\nvalidation winner (%)", labelpad=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r["model"] for r in rows])


def _draw_b(ax, rows: list, y, alpha: float):
    import numpy as np
    same = np.array([r["same_seed_rel_pct"] for r in rows])
    crs = np.array([r["cross_seed_rel_pct"] for r in rows])
    nine = np.array([r["nine_seed_rel_pct"] for r in rows])
    for yi, a, b in zip(y, same, crs):
        ax.plot([a, b], [yi, yi], color="0.6", linewidth=0.8, zorder=1)
    ax.scatter(same, y, s=12, color="#1b9e77", zorder=3, label="same seed", linewidths=0)
    ax.scatter(crs, y, s=12, facecolor="white", edgecolor="#d95f02", linewidth=0.9, zorder=3,
               label="cross seed")
    ax.scatter(nine, y, s=14, marker="x", color="0.25", linewidth=0.8, zorder=4,
               label="9-seed val. mean")
    for yi, r in zip(y, rows):
        p = r["p_holm_same_vs_cross"]
        if p == p and p < alpha:
            ax.text(0.965, yi - 0.25, "*", transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=8)
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_xlim(-0.05, 30)
    ax.set_xticks([0, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "1", "2", "5", "10", "20"])
    ax.set_xlabel("Relative regret (%)", labelpad=1.5)
    return ax.get_legend_handles_labels()


def _draw_c(ax, rows: list, y):
    import numpy as np
    jm = np.array([r["jaccard_mean"] for r in rows])
    am = np.array([r["ao_mean"] for r in rows])
    off = 0.17
    ax.errorbar(jm, y + off, xerr=[jm - [r["jaccard_min"] for r in rows],
                                   [r["jaccard_max"] for r in rows] - jm],
                fmt="s", ms=2.6, color="#377eb8", elinewidth=0.7, capsize=0,
                label="Jaccard@10")
    ax.errorbar(am, y - off, xerr=[am - [r["ao_min"] for r in rows],
                                   [r["ao_max"] for r in rows] - am],
                fmt="o", ms=2.6, color="#e41a1c", elinewidth=0.7, capsize=0, label="AO@10")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("Cross-seed list agreement", labelpad=1.5)
    return ax.get_legend_handles_labels()


def _style(ax, y, show_yticklabels: bool) -> None:
    ax.tick_params(length=2, pad=1.5)
    ax.grid(axis="x", linewidth=0.35, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    if not show_yticklabels:
        ax.set_yticks(y)
        ax.set_yticklabels([])


def _dataset_brackets(fig, ax, rows: list, y, x_line: float, x_text: float) -> None:
    """Dataset name next to each block of rows; x in figure coordinates."""
    from matplotlib.lines import Line2D
    inv = fig.transFigure.inverted()
    for d in DATASET_ORDER:
        ys = [yi for yi, r in zip(y, rows) if r["dataset"] == d]
        if not ys:
            continue
        y0 = inv.transform(ax.transData.transform((0, min(ys))))[1]
        y1 = inv.transform(ax.transData.transform((0, max(ys))))[1]
        fig.add_artist(Line2D([x_line, x_line], [y0 - 0.02, y1 + 0.02], color="0.3",
                              linewidth=0.6))
        fig.text(x_text, (y0 + y1) / 2, _stylize_dataset(d), rotation=90, ha="center",
                 va="center", fontsize=6.5)


def _build(rows: list, out_path: Path, alpha: float) -> None:
    """Combined three-panel figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _rcparams(plt)
    y = _row_positions(rows)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.45))
    left, bottom, height = 0.155, 0.165, 0.66
    axa = fig.add_axes((left, bottom, 0.215, height))
    axb = fig.add_axes((left + 0.25, bottom, 0.29, height), sharey=axa)
    axc = fig.add_axes((left + 0.575, bottom, 0.265, height), sharey=axa)
    _draw_a(axa, rows, y)
    hb, lb = _draw_b(axb, rows, y, alpha)
    hc, lc = _draw_c(axc, rows, y)
    fig.legend(hb + hc, lb + lc, loc="upper center", bbox_to_anchor=(0.56, 1.005), ncol=5,
               frameon=False, handletextpad=0.25, columnspacing=0.9, borderaxespad=0.1)
    for ax, tag in ((axa, "(a)"), (axb, "(b)"), (axc, "(c)")):
        _style(ax, y, show_yticklabels=True)
        ax.text(0.0, 1.035, tag, transform=ax.transAxes, fontsize=7, fontweight="bold",
                ha="left", va="bottom")
    for ax in (axb, axc):
        plt.setp(ax.get_yticklabels(), visible=False)
    _dataset_brackets(fig, axa, rows, y, 0.03, 0.018)
    fig.savefig(out_path)
    plt.close(fig)


def _build_panels(rows: list, out_dir: Path, alpha: float) -> list:
    """One PDF per panel, without (a)/(b)/(c) tags, for \\subcaptionbox/subfigure. Every file
    has the same height and the same bottom/top margins in inches, so the rows line up when
    the files are placed side by side at their natural width (see PANEL_SPECS)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _rcparams(plt)
    y = _row_positions(rows)
    paths = []
    for name in ("a", "b", "c"):
        w, l_in, r_in = PANEL_SPECS[name]
        fig = plt.figure(figsize=(w, PANEL_H_IN))
        ax = fig.add_axes((l_in / w, PANEL_BOTTOM_IN / PANEL_H_IN, (w - l_in - r_in) / w,
                           (PANEL_H_IN - PANEL_BOTTOM_IN - PANEL_TOP_IN) / PANEL_H_IN))
        if name == "a":
            _draw_a(ax, rows, y)
            _style(ax, y, show_yticklabels=True)
            _dataset_brackets(fig, ax, rows, y, 0.10 / w, 0.05 / w)
        elif name == "b":
            h, lab = _draw_b(ax, rows, y, alpha)
            _style(ax, y, show_yticklabels=False)
            ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                      frameon=False, handletextpad=0.25, columnspacing=0.7, borderaxespad=0.0)
        else:
            h, lab = _draw_c(ax, rows, y)
            _style(ax, y, show_yticklabels=False)
            ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                      frameon=False, handletextpad=0.25, columnspacing=0.7, borderaxespad=0.0)
        path = out_dir / f"selection_summary_{name}.pdf"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    fig_path = OUT_DIR / "selection_summary.pdf"
    csv_path = OUT_DIR / "selection_summary.csv"
    panel_paths = [OUT_DIR / f"selection_summary_{n}.pdf" for n in PANEL_SPECS]
    if skip.already_done(fig_path, csv_path, *panel_paths, force=args.force):
        print(f"14_build_selection_summary_figure.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "matplotlib"], cfg)

    rows = _collect(cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")
    _build(rows, fig_path, cfg.thresholds.get("alpha", 0.05))
    print(f"wrote {fig_path}")
    for path in _build_panels(rows, OUT_DIR, cfg.thresholds.get("alpha", 0.05)):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
