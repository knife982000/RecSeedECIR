#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/20_build_rq1_summary_figure.py — the paper's RQ1 summary figure
for all 12 model-dataset pairs (replaces 14_build_selection_summary_figure.py's symlog version).
One row per pair, grouped by dataset, three panels sharing the rows:

  (a) selection: share of the 10 seeds won by the most frequent validation winner (bar, %),
      the number of distinct winners out of the grid size ("k of |C|"), and the configuration's
      share of test variance, ICC(1) (diamond, x 100; negative values drawn at 0)
      [winners: 11's regret_matrix.csv; ICC: 17's pair_summary.csv];
  (b) ABSOLUTE regret in NDCG@10 points (x 1e-3, linear axis): same-seed and cross-seed
      selection (11's regret matrix, as in 17's pair_summary.csv) and selection on the mean
      validation NDCG@10 of the nine other seeds (computed here from config_seed_means.csv with
      13_build_multiseed_selection.py's rule, oracle of the evaluation seed); an asterisk marks
      pairs whose exact matching-permutation test (17) is significant after Holm's correction;
  (c) cross-seed list agreement: Jaccard@10 averaged over seed pairs and users
      (sim_analysis/{group}/summary_test.csv), mean over configurations with the min-max range.
All text is at least 7 pt at the LNCS text width; markers differ in shape and fill so the
figure reads in grayscale.

Output (ecir_paper/rq1_generality/output/rq1_summary_figure/):
  rq1_summary.pdf         combined three-panel figure
  rq1_summary_{a,b,c}.pdf the same panels as separate files (no panel tags, same height and
                          vertical margins, so the rows align when placed with subcaption)
  rq1_summary.csv     every number drawn, one row per pair

Usage:
    python3 20_build_rq1_summary_figure.py
    python3 20_build_rq1_summary_figure.py --force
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
    OUT_DIR = RQ1_OUT / "rq1_summary_figure"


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
    import pandas as pd
    regret = pd.read_csv(RQ1_OUT / "seed_means" / "regret_matrix.csv")
    means = pd.read_csv(RQ1_OUT / "seed_means" / "config_seed_means.csv")
    pairs = pd.read_csv(RQ1_OUT / "rq1_inference" / "pair_summary.csv").set_index("group")
    rows = []
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            group = cfgmod.group_name(model, dataset, cfg.coverage["protocol"])
            if group not in pairs.index:
                continue
            g = regret[regret["group"] == group]
            winners = g[g["sel_seed"] == g["eval_seed"]]["chosen_config"].tolist()
            counts = Counter(winners)
            m = means[means["group"] == group]
            cfgs = sorted(m["config"].unique())
            seeds = sorted(m["seed"].unique())
            V = m.pivot(index="config", columns="seed", values="val").loc[cfgs, seeds].to_numpy()
            T = m.pivot(index="config", columns="seed", values="test").loc[cfgs, seeds].to_numpy()
            nine = []
            for j in range(len(seeds)):
                others = [k for k in range(len(seeds)) if k != j]
                c = int(V[:, others].mean(axis=1).argmax())
                nine.append(T[:, j].max() - T[c, j])
            sim = _read(cfg.paths["sim_analysis_dir"] / group / "summary_test.csv")
            jac = np.array([float(r["mean_jaccard_mean"]) for r in sim])
            p = pairs.loc[group]
            rows.append({
                "group": group, "model": model, "dataset": dataset, "n_configs": len(cfgs),
                "n_distinct_winners": len(counts),
                "mode_share_pct": 100.0 * counts.most_common(1)[0][1] / len(winners),
                "icc_test": float(p["icc_test"]),
                "same_abs": float(p["same_abs"]), "cross_abs": float(p["cross_abs"]),
                "nine_abs": float(np.mean(nine)),
                "perm_p_rel_holm": float(p["perm_p_rel_holm"]),
                "jaccard_mean": float(jac.mean()), "jaccard_min": float(jac.min()),
                "jaccard_max": float(jac.max())})
    return rows


PANEL_H_IN = 2.55                       # every panel file has the combined figure's height
PANEL_BOTTOM_IN, PANEL_TOP_IN = 0.36, 0.56  # identical margins keep the rows aligned across files
PANEL_SPECS = {                          # name -> (figure width, left margin, right margin) in in
    "a": (1.95, 0.78, 0.05),
    "b": (1.75, 0.08, 0.14),
    "c": (1.05, 0.08, 0.14),
}


def _rcparams(plt) -> None:
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})


def _row_positions(rows: list):
    import numpy as np
    block = np.array([DATASET_ORDER.index(r["dataset"]) for r in rows])
    return np.arange(len(rows))[::-1].astype(float) + (2 - block) * 0.7


def _draw_a(ax, rows: list, y):
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    share = np.array([r["mode_share_pct"] for r in rows])
    icc = np.array([max(0.0, r["icc_test"]) * 100 for r in rows])
    ax.barh(y, share, height=0.62, color="0.72", edgecolor="0.3", linewidth=0.4)
    ax.scatter(icc, y, marker="D", s=13, facecolor="black", edgecolor="black", linewidth=0.4,
               zorder=3)
    for yi, r in zip(y, rows):
        ax.text(108, yi, f"{r['n_distinct_winners']} of {r['n_configs']}", va="center",
                ha="left", fontsize=7)
    ax.set_xlim(0, 146)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Share (%)", labelpad=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r["model"] for r in rows])
    return ([Patch(facecolor="0.72", edgecolor="0.3", linewidth=0.4, label="top winner"),
             Line2D([], [], marker="D", color="black", linestyle="none", ms=3.5, label="ICC")],
            ["top winner", "ICC"])


def _draw_b(ax, rows: list, y, alpha: float):
    import numpy as np
    same = np.array([r["same_abs"] for r in rows]) * 1e3
    crs = np.array([r["cross_abs"] for r in rows]) * 1e3
    nine = np.array([r["nine_abs"] for r in rows]) * 1e3
    for yi, a, b in zip(y, same, crs):
        ax.plot([a, b], [yi, yi], color="0.55", linewidth=0.8, zorder=1)
    ax.scatter(same, y, s=15, color="black", zorder=3, linewidths=0, label="same seed")
    ax.scatter(crs, y, s=15, facecolor="white", edgecolor="black", linewidth=0.8, zorder=3,
               label="cross seed")
    ax.scatter(nine, y, s=17, marker="x", color="0.35", linewidth=0.8, zorder=4,
               label="9-seed mean")
    for yi, r in zip(y, rows):
        p = r["perm_p_rel_holm"]
        if p == p and p < alpha:
            ax.text(2.32, yi, "*", va="center", ha="left", fontsize=9)
    ax.set_xlim(-0.05, 2.45)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel("Regret (NDCG@10 $\\times 10^{-3}$)", labelpad=1.5)
    return ax.get_legend_handles_labels()


def _draw_c(ax, rows: list, y) -> None:
    import numpy as np
    jm = np.array([r["jaccard_mean"] for r in rows])
    ax.errorbar(jm, y, xerr=[jm - [r["jaccard_min"] for r in rows],
                             [r["jaccard_max"] for r in rows] - jm],
                fmt="s", ms=3, color="black", mfc="0.6", elinewidth=0.7, capsize=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Jaccard@10", labelpad=1.5)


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
                 va="center", fontsize=7.5)


def _build(rows: list, out_path: Path, alpha: float) -> None:
    """Combined three-panel figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _rcparams(plt)
    y = _row_positions(rows)
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.55))
    left, bottom, height = 0.165, 0.14, 0.64
    axa = fig.add_axes((left, bottom, 0.235, height))
    axb = fig.add_axes((left + 0.305, bottom, 0.29, height), sharey=axa)
    axc = fig.add_axes((left + 0.655, bottom, 0.175, height), sharey=axa)
    ha, la = _draw_a(axa, rows, y)
    axa.legend(ha, la, loc="lower center", bbox_to_anchor=(0.36, 1.02), ncol=2, frameon=False,
               handlelength=1.1, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0)
    hb, lb = _draw_b(axb, rows, y, alpha)
    axb.legend(hb, lb, loc="lower center", bbox_to_anchor=(0.6, 1.02), ncol=3, frameon=False,
               handletextpad=0.15, columnspacing=0.6, borderaxespad=0.0)
    _draw_c(axc, rows, y)
    for ax, tag in ((axa, "(a)"), (axb, "(b)"), (axc, "(c)")):
        _style(ax, y, show_yticklabels=True)
        ax.text(-0.02, 1.13, tag, transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                ha="right", va="bottom")
    for ax in (axb, axc):
        plt.setp(ax.get_yticklabels(), visible=False)
    _dataset_brackets(fig, axa, rows, y, 0.03, 0.017)
    fig.savefig(out_path)
    plt.close(fig)


def _build_panels(rows: list, out_dir: Path, alpha: float) -> list:
    """One PDF per panel, without (a)/(b)/(c) tags, for subfigure/subcaption. All files have
    the same height and the same bottom/top margins in inches, so the rows line up when the
    files are placed side by side at their natural width (see PANEL_SPECS)."""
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
            h, lab = _draw_a(ax, rows, y)
            _style(ax, y, show_yticklabels=True)
            _dataset_brackets(fig, ax, rows, y, 0.10 / w, 0.05 / w)
            ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                      frameon=False, handlelength=1.1, handletextpad=0.3, columnspacing=0.8,
                      borderaxespad=0.0)
        elif name == "b":
            h, lab = _draw_b(ax, rows, y, alpha)
            _style(ax, y, show_yticklabels=False)
            ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                      frameon=False, handletextpad=0.15, columnspacing=0.6, borderaxespad=0.0)
        else:
            _draw_c(ax, rows, y)
            _style(ax, y, show_yticklabels=False)
        path = out_dir / f"rq1_summary_{name}.pdf"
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
    fig_path = OUT_DIR / "rq1_summary.pdf"
    csv_path = OUT_DIR / "rq1_summary.csv"
    panel_paths = [OUT_DIR / f"rq1_summary_{n}.pdf" for n in PANEL_SPECS]
    if skip.already_done(fig_path, csv_path, *panel_paths, force=args.force):
        print(f"20_build_rq1_summary_figure.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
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
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
