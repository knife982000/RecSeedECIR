#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/16_build_group_outputs.py — the paper's RQ3 table and figure,
built from the outputs of 13_build_training_profile_groups.py (group sizes and profiles),
14_build_group_regret.py (regret per group and Niche - Blockbuster-focused contrasts) and
15_build_group_stability.py (list stability). Nothing is recomputed.

Table (one row per dataset and group; tie seed 0; means over the four models of the dataset):
  users, median training-profile size, attainable NDCG@10 (mean over evaluation seeds of the
  group's best configuration), same-seed regret, cross-seed regret and the seed increment
  (cross - same), each in NDCG@10 points and in % of the attainable NDCG@10, and mean
  Jaccard@10 list stability.
Figure (one row per model-dataset pair, grouped by dataset, full model names):
  (a) Niche minus Blockbuster-focused seed increment in NDCG@10 points (x 1e-3): estimate and 95%
      user-bootstrap interval for tie seed 0 (filled) and the estimate for tie seed 1 (open);
  (b) partial Spearman correlation of list stability with the mean training popularity of the
      user's profile, controlling for log profile size, with its 95% user-bootstrap interval.
Markers differ by dataset in shape; all text is at least 7 pt at the LNCS text width.

Output (ecir_paper/rq3_distribution/output/group_outputs/):
  rq3_groups.tex, rq3_groups.csv, rq3_contrasts.pdf, rq3_contrasts.csv (with the half-width of
  each 95% interval), rq3_contrast_halfwidths.csv (min/max half-width per dataset)

Usage:
    python3 16_build_group_outputs.py
    python3 16_build_group_outputs.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global RQ3_OUT, OUT_DIR
    RQ3_OUT = cfg.out_dir("rq3")
    OUT_DIR = RQ3_OUT / "group_outputs"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8
DATASETS = ["ml-1m", "steam-merged"]
MODEL_ORDER = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
SEGMENTS = [("niche", "Niche"), ("diverse", "Diverse"), ("blockbuster_focused", "Blockbuster")]


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "steam-merged": "Steam"}.get(dataset, dataset)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    outs = [OUT_DIR / n for n in ("rq3_groups.tex", "rq3_groups.csv", "rq3_contrasts.pdf",
                                  "rq3_contrasts.csv")]
    if skip.already_done(*outs, force=args.force):
        print(f"16_build_group_outputs.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summ = pd.read_csv(RQ3_OUT / "train_groups" / "train_groups_summary.csv")
    reg = pd.read_csv(RQ3_OUT / "group_regret" / "group_regret_per_pair.csv")
    con = pd.read_csv(RQ3_OUT / "group_regret" / "group_contrast_per_pair.csv")
    stab = pd.read_csv(RQ3_OUT / "group_stability" / "stability_groups.csv")
    part = pd.read_csv(RQ3_OUT / "group_stability" / "stability_partial.csv")

    rows = []
    for dataset in DATASETS:
        for seg, label in SEGMENTS:
            s = summ[(summ["dataset"] == dataset) & (summ["group"] == seg)].iloc[0]
            r = reg[(reg["grouping"] == "tie_seed0") & (reg["dataset"] == dataset)
                    & (reg["group"] == seg)]
            j = stab[(stab["grouping"] == "tie_seed0") & (stab["dataset"] == dataset)]
            rows.append({"dataset": dataset, "group": seg, "label": label,
                         "users": int(s["users"]), "median_train": float(s["median_train"]),
                         "attainable": r["attainable"].mean(), "same_abs": r["same_abs"].mean(),
                         "cross_abs": r["cross_abs"].mean(), "delta_abs": r["delta_abs"].mean(),
                         "delta_rel": r["delta_rel"].mean(), "cross_rel": r["cross_rel"].mean(),
                         "same_rel": r["same_rel"].mean(),
                         "jaccard": j[f"mean_{seg}"].mean(), "hits_min": int(r["hits_min"].min())})
    tab = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / "rq3_groups.csv", index=False)
    lines = ["% auto-generated by ecir_paper/rq3_distribution/scripts/16_build_group_outputs.py",
             "\\begin{tabular}{@{}ll rr c ccc ccc c@{}}", "\\toprule",
             " & & & & & \\multicolumn{3}{c}{Regret ($\\times 10^{-3}$)} & "
             "\\multicolumn{3}{c}{Regret (\\%)} & \\\\",
             "\\cmidrule(lr){6-8} \\cmidrule(lr){9-11}",
             "Dataset & Group & Users & Profile & Attain. & same & cross & incr. & same & cross & "
             "incr. & Jacc. \\\\", "\\midrule"]
    for i, r in tab.iterrows():
        if i and r["group"] == SEGMENTS[0][0]:
            lines.append("\\addlinespace[2pt]")
        ds = _stylize_dataset(r["dataset"]) if r["group"] == SEGMENTS[0][0] else ""
        lines.append(f"{ds} & {r['label']} & {r['users']:,} & {r['median_train']:g} & "
                     f"{r['attainable']:.3f} & {1e3 * r['same_abs']:.2f} & {1e3 * r['cross_abs']:.2f}"
                     f" & {1e3 * r['delta_abs']:.2f} & {r['same_rel']:.2f} & {r['cross_rel']:.2f} & "
                     f"{r['delta_rel']:.2f} & {r['jaccard']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT_DIR / "rq3_groups.tex").write_text("\n".join(lines))

    # figure data
    fig_rows = []
    for dataset in DATASETS:
        for model in MODEL_ORDER:
            c0 = con[(con["grouping"] == "tie_seed0") & (con["model"] == model)
                     & (con["dataset"] == dataset)].iloc[0]
            c1 = con[(con["grouping"] == "tie_seed1") & (con["model"] == model)
                     & (con["dataset"] == dataset)].iloc[0]
            p = part[(part["model"] == model) & (part["dataset"] == dataset)].iloc[0]
            fig_rows.append({"model": model, "dataset": dataset,
                             "delta_abs_diff": c0["delta_abs_diff"],
                             "delta_abs_ci_lo": c0["delta_abs_ci_lo"],
                             "delta_abs_ci_hi": c0["delta_abs_ci_hi"],
                             "delta_abs_perm_p": c0["delta_abs_perm_p"],
                             "delta_abs_ci_halfwidth": (c0["delta_abs_ci_hi"] - c0["delta_abs_ci_lo"]) / 2,
                             "delta_abs_diff_seed1": c1["delta_abs_diff"],
                             "partial_rho": p["partial_rho"], "partial_ci_lo": p["ci_lo"],
                             "partial_ci_hi": p["ci_hi"]})
    fr = pd.DataFrame(fig_rows)
    fr.to_csv(OUT_DIR / "rq3_contrasts.csv", index=False)
    hw = (fr.groupby("dataset")["delta_abs_ci_halfwidth"].agg(["min", "max"]).reset_index())
    hw.to_csv(OUT_DIR / "rq3_contrast_halfwidths.csv", index=False)
    print(hw.to_string())

    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})
    n = len(fr)
    block = np.array([DATASETS.index(d) for d in fr["dataset"]])
    y = np.arange(n)[::-1].astype(float) + (1 - block) * 0.7
    marker = {"ml-1m": "o", "steam-merged": "s"}
    fig = plt.figure(figsize=(TEXTWIDTH_IN, 2.1))
    axa = fig.add_axes((0.2, 0.25, 0.36, 0.59))
    axb = fig.add_axes((0.63, 0.25, 0.33, 0.59), sharey=axa)
    for yi, (_, r) in zip(y, fr.iterrows()):
        m = marker[r["dataset"]]
        axa.plot([1e3 * r["delta_abs_ci_lo"], 1e3 * r["delta_abs_ci_hi"]], [yi, yi], color="black",
                 linewidth=0.8)
        axa.plot(1e3 * r["delta_abs_diff"], yi, marker=m, color="black", ms=4, linestyle="none")
        axa.plot(1e3 * r["delta_abs_diff_seed1"], yi - 0.28, marker=m, mfc="white", mec="0.35",
                 ms=3.5, linestyle="none")
        axb.plot([r["partial_ci_lo"], r["partial_ci_hi"]], [yi, yi], color="black", linewidth=0.8)
        axb.plot(r["partial_rho"], yi, marker=m, color="black", ms=4, linestyle="none")
    for ax in (axa, axb):
        ax.axvline(0, color="0.4", linewidth=0.7, linestyle="--", zorder=0)
        ax.tick_params(length=2, pad=1.5)
        ax.grid(axis="x", linewidth=0.35, alpha=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axa.set_yticks(y)
    axa.set_yticklabels(fr["model"])
    plt.setp(axb.get_yticklabels(), visible=False)
    axa.set_ylim(y.min() - 0.7, y.max() + 0.6)
    axa.set_xlabel("Niche $-$ Blockbuster increment\n(NDCG@10 $\\times 10^{-3}$)", labelpad=1.5)
    axb.set_xlabel("Partial $\\rho$(stability, profile\npopularity $\\mid$ profile size)",
                   labelpad=1.5)
    axb.set_xlim(-0.05, 0.55)
    axa.legend(handles=[Line2D([], [], marker="o", color="black", linestyle="none", ms=4,
                               label="tie seed 0"),
                        Line2D([], [], marker="o", mfc="white", mec="0.35", linestyle="none",
                               ms=3.5, label="tie seed 1")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    inv = fig.transFigure.inverted()
    for d in DATASETS:
        ys = [yi for yi, dd in zip(y, fr["dataset"]) if dd == d]
        y0 = inv.transform(axa.transData.transform((0, min(ys))))[1]
        y1 = inv.transform(axa.transData.transform((0, max(ys))))[1]
        fig.add_artist(Line2D([0.035, 0.035], [y0 - 0.03, y1 + 0.03], color="0.3", linewidth=0.6))
        fig.text(0.02, (y0 + y1) / 2, _stylize_dataset(d), rotation=90, ha="center",
                 va="center", fontsize=7.5)
    fig.text(0.075, 0.94, "(a)", fontsize=7.5, fontweight="bold")
    fig.text(0.585, 0.94, "(b)", fontsize=7.5, fontweight="bold")
    fig.savefig(OUT_DIR / "rq3_contrasts.pdf")
    plt.close(fig)
    print("\n".join(lines))
    print(fr.round(5).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
