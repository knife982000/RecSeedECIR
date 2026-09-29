#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/10_build_agreement_figures.py — one standalone,
titled ("{model} | {dataset}") cross-seed agreement bar chart per (model, dataset) group,
saved directly as {model}_{dataset}.pdf in its own agreement/ folder.

Formerly 10_copy_agreement_figures.py, which just copied and renamed the already-rendered
panels 03_build_figure_grid.py's make_agreement_bars_panels_ext() produces in
figures_all_groups/ -- renamed and rewritten here to instead RECOMPUTE each panel directly from
sim_analysis/{group}/summary_test.csv (same source data, same Jaccard@k/AO@k horizontal-bar
design, config sort/label helpers duplicated from 03's own -- not imported, per this project's
established per-script self-containment convention), because 03's panels are deliberately sized
for grid alignment across many neighbouring panels (fixed margins, a generous 30%
legend-reserved x-padding) and read as too much dead space once a panel stands alone. Here:
smaller fixed margins, a much smaller legend x-padding (still guarantees no bar/legend overlap,
since Jaccard/AO values are bounded in [0, 1] by construction), and bbox_inches="tight" on save
to auto-crop any residual margin -- a noticeably better-filled, less whitespace-heavy figure.

Per-group figure builds run across a process pool (common/parallel.py) -- matplotlib rendering
is CPU-bound, same reasoning 08_build_val_test_seed_figure.py's own docstring gives for using
threads over processes for I/O-bound work, inverted here since this work is CPU-bound instead.

Output:
  agreement/{model}_{dataset}.pdf   one bar-chart figure per (model, dataset) group

Usage:
    python3 10_build_agreement_figures.py
    python3 10_build_agreement_figures.py --config ../../config_test.yaml   # 1 group, quick
    python3 10_build_agreement_figures.py --force
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402

# 03_build_figure_grid.py's F3E_* constants (LM=0.85, BOT=0.24, TOP=0.12, XPAD=0.30) are tuned
# so every panel aligns to the same grid cell size across many neighbours -- a standalone
# figure has no such constraint. The two actual whitespace-reduction levers here are (a)
# LEGEND_XPAD, cut from 0.30 to 0.12 (that reserved-for-the-legend x-range past 1.0 was the
# single biggest source of dead space in the original), and (b) bbox_inches="tight" on save
# (below), which crops the final PDF to the true rendered content regardless of how generous
# these declared margins are -- so LEFT/BOTTOM/TOP_MARGIN below are deliberately generous
# (some larger than 03's own) purely as clipping insurance for the title/tick labels; they
# don't add final whitespace, "tight" trims whatever they overshoot by.
LEFT_MARGIN = 0.70    # inches reserved for y-axis config labels
BOTTOM_MARGIN = 0.42  # inches reserved for x-axis ticks + label
TOP_MARGIN = 0.30     # inches reserved for the title
ROW_HEIGHT = 0.17      # inches per config row
MIN_HEIGHT = 0.55      # inches, floor for very short (few-config) groups
PLOT_WIDTH = 2.1       # inches, the [0, 1]-range bar area itself
LEGEND_XPAD = 0.12     # fraction of PLOT_WIDTH reserved past x=1 for the legend (was 0.30)
FONT = 6.5
FONT_TITLE = 7.0

YLABEL_BY_MODEL = {"BPR": "Emb", "NeuMF": "Emb-MLP", "BERT4Rec": "Hid-L-H", "SASRec": "Hid-L-H"}


def _stylize_dataset(dataset: str) -> str:
    low = dataset.lower()
    if low.startswith("ml-"):
        return "ML-" + dataset.split("-", 1)[1].upper()
    if low.endswith("-merged"):
        return dataset.rsplit("-", 1)[0].capitalize()
    if "-" in dataset:
        return dataset.split("-", 1)[0].capitalize()
    return dataset.capitalize()


def _cfg_toks(config: str) -> list:
    """Numbers-only hyperparameter tokens: 'mfemb128_mlp256x128' -> ['128', '256;128'],
    'hid128_l2_h4' -> ['128', '2', '4'], 'emb32' -> ['32']."""
    return [re.sub(r"^[a-zA-Z]+", "", tok).replace("x", ";") for tok in config.split("_")]


def _cfg_label_flat(config: str) -> str:
    """One-line label for the y axis, hyperparameters separated by hyphens:
    '128-256;128', '128-2-4', '32'."""
    return "-".join(_cfg_toks(config))


def _cfg_sort_key(config: str) -> tuple:
    """Ascending by embedded numbers, so 64 < 128 < 256 rather than alphabetical."""
    return tuple(int(n) for n in re.findall(r"\d+", config))


def _build_one(payload: tuple):
    """Module-level (picklable) worker: one group, one figure."""
    sim_dir, out_dir, model, dataset, protocol = payload
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    group = cfgmod.group_name(model, dataset, protocol)
    src = sim_dir / group / "summary_test.csv"
    if not src.exists():
        return None, f"missing {src}"
    df = pd.read_csv(src)
    df = df.dropna(subset=["mean_jaccard_mean", "mean_ao_mean"]).copy()
    df["_key"] = df["config"].map(_cfg_sort_key)
    df = df.sort_values("_key", ascending=False)

    labels = [_cfg_label_flat(c) for c in df["config"]]
    y = np.arange(len(df))
    width = 0.38

    plot_h = max(MIN_HEIGHT, ROW_HEIGHT * len(df))
    plot_w = PLOT_WIDTH * (1 + LEGEND_XPAD)
    W = LEFT_MARGIN + plot_w + 0.05
    H = BOTTOM_MARGIN + plot_h + TOP_MARGIN
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([LEFT_MARGIN / W, BOTTOM_MARGIN / H, plot_w / W, plot_h / H])

    ax.barh(y - width / 2, df["mean_jaccard_mean"], width,
           xerr=df["mean_jaccard_std"].fillna(0), label="Jaccard@k",
           color="#4878CF", ecolor="#2a4a8a", capsize=1.2,
           error_kw=dict(elinewidth=0.5, capthick=0.5))
    ax.barh(y + width / 2, df["mean_ao_mean"], width,
           xerr=df["mean_ao_std"].fillna(0), label="AO@k",
           color="#6ACC65", ecolor="#3a7a3a", capsize=1.2,
           error_kw=dict(elinewidth=0.5, capthick=0.5))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FONT)
    ax.set_ylabel(YLABEL_BY_MODEL.get(model, model), fontsize=FONT, labelpad=2)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"], fontsize=FONT)
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.tick_params(axis="y", length=1.5, pad=1)
    ax.set_xlim(0, 1 + LEGEND_XPAD)
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.set_title(f"{model} | {_stylize_dataset(dataset)}", fontsize=FONT_TITLE, pad=2)
    ax.set_xlabel("Agreement across seed pairs (± std)", fontsize=FONT, labelpad=1.5)
    ax.legend(loc="center right", fontsize=5.5, handlelength=1.2, borderpad=0.3,
             labelspacing=0.3)
    for s in ax.spines.values():
        s.set_linewidth(0.5)

    out_path = out_dir / f"{model}_{_stylize_dataset(dataset)}.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"10_build_agreement_figures.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    sim_dir = cfg.paths["sim_analysis_dir"]
    out_dir = cfg.out_dir("rq1", "agreement")
    out_paths = [out_dir / f"{model}_{_stylize_dataset(dataset)}.pdf"
                for model, dataset, _protocol in groups]
    if skip.already_done(*out_paths, force=args.force):
        print(f"10_build_agreement_figures.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = [(sim_dir, out_dir, model, dataset, protocol)
               for model, dataset, protocol in groups]
    results = parallel.run_parallel(_build_one, payloads, cfg, use_processes=True,
                                    desc="10_build_agreement_figures.py: per-group figure build")

    ok = True
    for out_path, err in results:
        if err:
            print(f"10_build_agreement_figures.py: WARNING — {err}", file=sys.stderr)
            ok = False
        else:
            print(f"wrote {out_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
