#!/usr/bin/env python3
"""ecir_paper/rq3_distribution/scripts/17_build_group_figure.py — RQ3 figure per user group,
replacing rq3_contrasts.pdf with a per-group view.

For every model on ML-1M and Steam, one marker per training-profile group (Niche, Diverse,
Blockbuster-focused; tie seed 0):
  (a, b) seed increment Delta_g (cross- minus same-seed regret, NDCG@10 x 1e-3) with its 95%
         seed-bootstrap interval (14_build_group_regret.py, group_regret_per_pair.csv);
  (c, d) list stability, mean Jaccard@10 between two seeds (15_build_group_stability.py,
         stability_groups.csv).
Nothing is recomputed here.

Output: ecir_paper/rq3_distribution/output/group_outputs/rq3_groups_figure.pdf

Usage:
    python3 17_build_group_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
DATASETS = [("ml-1m", "ML-1M"), ("steam-merged", "Steam")]
MODELS = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
GROUPS = [("niche", "Niche", "#d62728"), ("diverse", "Diverse", "#1f9bcf"),
          ("blockbuster_focused", "Blockbuster-focused", "#2ca02c")]
OFFSET = {"niche": -0.22, "diverse": 0.0, "blockbuster_focused": 0.22}


def main() -> int:
    reg = pd.read_csv(OUT / "group_regret" / "group_regret_per_pair.csv")
    reg = reg[reg["grouping"] == "tie_seed0"]
    stab = pd.read_csv(OUT / "group_stability" / "stability_groups.csv")
    stab = stab[stab["grouping"] == "tie_seed0"]

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0),
                             gridspec_kw={"wspace": 0.22, "hspace": 0.42})
    for k, (ds, label) in enumerate(DATASETS):
        ax_r, ax_s = axes[0, k], axes[1, k]
        for gkey, glabel, color in GROUPS:
            xs, ys, lo, hi, js = [], [], [], [], []
            for i, m in enumerate(MODELS):
                r = reg[(reg["model"] == m) & (reg["dataset"] == ds) & (reg["group"] == gkey)].iloc[0]
                s = stab[(stab["model"] == m) & (stab["dataset"] == ds)].iloc[0]
                xs.append(i + OFFSET[gkey])
                ys.append(1e3 * r["delta_abs"])
                lo.append(1e3 * (r["delta_abs"] - r["delta_abs_seedboot_lo"]))
                hi.append(1e3 * (r["delta_abs_seedboot_hi"] - r["delta_abs"]))
                js.append(s[f"mean_{gkey}"])
            ax_r.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=color, ms=4.5, capsize=2,
                          lw=1, label=glabel)
            ax_s.plot(xs, js, "o", color=color, ms=5, label=glabel)
        ax_r.axhline(0, color="0.5", lw=0.8, ls="--")
        ax_r.set_title(f"({'ab'[k]}) Seed increment, {label}")
        ax_s.set_title(f"({'cd'[k]}) List stability, {label}")
        ax_r.set_ylabel(r"$\Delta_g$ (NDCG@10 $\times10^{-3}$)" if k == 0 else "")
        ax_s.set_ylabel("Jaccard@10" if k == 0 else "")
        for ax in (ax_r, ax_s):
            ax.set_xticks(range(len(MODELS)))
            ax.set_xticklabels(MODELS)
            ax.set_xlim(-0.5, len(MODELS) - 0.5)
            for i in range(len(MODELS) - 1):
                ax.axvline(i + 0.5, color="0.9", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    out = OUT / "group_outputs" / "rq3_groups_figure.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
