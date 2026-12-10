#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/16_build_position_figure.py — the paper's position figure (set
persistence by list position), redrawn from 14_build_list_pass.py's position_recurrence.csv.

For every occurrence of an item at position p of a user's top-10 list under seed s, c counts
the seeds whose list for that user contains the item. The figure plots the pairwise recurrence
E[(c - 1) / 9]: the probability that the item at position p of one seed's list appears anywhere
in the list of another, randomly chosen seed. It replaces the earlier criterion c >= 2 (the item
recurs under at least one of the nine other seeds), which is close to 1 for most positions and
is also written to the CSV (share_persistent). Line = mean over the configurations of the pair;
band = min-max over configurations (a spread indicator, not a confidence interval). The four
models differ in colour, marker and line style so the figure reads in grayscale; all text is at
least 7 pt at the LNCS text width.

The script also summarises positional agreement per pair from 14's list_pass_per_config.csv:
the prefix overlap |A@i n B@i| / i at depth 1 and 10 and AO@10, averaged over configurations, with
flags for pairs whose first items coincide less often than the lists overlap as sets
(overlap@1 < overlap@10) and whose AO@10 is below overlap@10.

Output (ecir_paper/rq2_mechanism/output/position_figure/):
  position_recurrence.pdf
  position_recurrence_summary.csv   per pair and position: mean/min/max over configurations of
                                    pairwise_recurrence and share_persistent
  agreement_by_pair.csv             per pair: jaccard10, overlap1, overlap10, ao10 (means over
                                    configurations) and the two flags; last row: counts

Usage:
    python3 16_build_position_figure.py
    python3 16_build_position_figure.py --force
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
    global IN_CSV, PASS_CSV, OUT_DIR
    IN_CSV = cfg.out_dir("rq2") / "list_pass" / "position_recurrence.csv"
    PASS_CSV = cfg.out_dir("rq2") / "list_pass" / "list_pass_per_config.csv"
    OUT_DIR = cfg.out_dir("rq2") / "position_figure"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8
DATASET_ORDER = ["ml-1m", "steam-merged", "Amazon-All-Beauty"]
STYLE = {"BPR": ("#1b4f9c", "o", "-"), "NeuMF": ("#d9730d", "s", "--"),
         "SASRec": ("#2a8a3e", "^", "-."), "BERT4Rec": ("#7a1f5c", "D", ":")}


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    fig_path = OUT_DIR / "position_recurrence.pdf"
    csv_path = OUT_DIR / "position_recurrence_summary.csv"
    agree_path = OUT_DIR / "agreement_by_pair.csv"
    if skip.already_done(fig_path, csv_path, agree_path, force=args.force):
        print(f"16_build_position_figure.py: already computed, skipping ({OUT_DIR})")
        return 0
    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(IN_CSV)
    agg = (df.groupby(["model", "dataset", "position"])
           .agg(pairwise_mean=("pairwise_recurrence", "mean"),
                pairwise_min=("pairwise_recurrence", "min"),
                pairwise_max=("pairwise_recurrence", "max"),
                persistent_mean=("share_persistent", "mean"),
                persistent_min=("share_persistent", "min"),
                persistent_max=("share_persistent", "max"),
                n_configs=("config", "nunique")).reset_index())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agg.to_csv(csv_path, index=False)
    lp = pd.read_csv(PASS_CSV)
    ag = (lp.groupby(["model", "dataset"])[["jaccard10", "overlap1", "overlap10", "ao10"]]
          .mean().reset_index())
    ag["overlap1_below_overlap10"] = ag["overlap1"] < ag["overlap10"]
    ag["ao10_below_overlap10"] = ag["ao10"] < ag["overlap10"]
    total = {"model": "COUNT", "dataset": f"{len(ag)} pairs",
             "overlap1_below_overlap10": int(ag["overlap1_below_overlap10"].sum()),
             "ao10_below_overlap10": int(ag["ao10_below_overlap10"].sum())}
    pd.concat([ag, pd.DataFrame([total])]).to_csv(agree_path, index=False)

    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 1.75), sharey=True)
    for ax, dataset in zip(axes, DATASET_ORDER):
        for model, (color, marker, ls) in STYLE.items():
            sub = agg[(agg["model"] == model) & (agg["dataset"] == dataset)].sort_values("position")
            if sub.empty:
                continue
            ax.fill_between(sub["position"], sub["pairwise_min"], sub["pairwise_max"],
                            color=color, alpha=0.13, linewidth=0)
            ax.plot(sub["position"], sub["pairwise_mean"], color=color, marker=marker,
                    linestyle=ls, markersize=3, linewidth=1.0, label=model,
                    markerfacecolor="white" if model in ("NeuMF", "BERT4Rec") else color)
        ax.set_title(_stylize_dataset(dataset), pad=2)
        ax.set_xticks([1, 2, 4, 6, 8, 10])
        ax.set_xlim(0.6, 10.4)
        ax.set_xlabel("List position")
        ax.grid(axis="y", linewidth=0.35, alpha=0.6)
        ax.tick_params(length=2, pad=1.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Recurrence probability")
    axes[0].set_ylim(0, 1.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.88))
    fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"wrote {csv_path}\nwrote {fig_path}")
    s = agg[agg["position"].isin([1, 10])].pivot_table(index=["model", "dataset"], columns="position",
                                                          values=["pairwise_mean", "persistent_mean"])
    print(s.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
