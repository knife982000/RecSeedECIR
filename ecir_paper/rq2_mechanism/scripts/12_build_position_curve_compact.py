#!/usr/bin/env python3
"""ecir_paper/rq2_mechanism/scripts/12_build_position_curve_compact.py — print-sized version of
ecir_paper/rq2_mechanism/scripts/04_build_h4_rank_persistence.py's h4_position_curve.pdf, for
the LNCS paper (one full \\textwidth figure, 7pt text at 100% scale).

04 only writes the rendered figure, not the per-position numbers behind it, so this script
recomputes them from results/{group}/{config}/recs_{config}_seed_{N}.csv with the same
definition 04 uses: every raw (seed, user, position) occurrence inherits the persistent/unique
label of its (user, item) pair (persistent = the item is in >=2 of that user's per-seed top-k
lists), and P(occurrence is persistent) is computed per list position, per config. Only users
present in every seed's list file are counted (04's common_users convention). The computation is
vectorised with numpy (item ids factorised to int codes) instead of 04's per-user Python loop;
the counts are identical.

Per-config values are written to CSV first, so re-plotting never needs the raw lists again.
The figure keeps 04's convention: line = mean across a group's configs, shaded band = min/max
across configs (a spread indicator, not a confidence interval).

Output (ecir_paper/rq2_mechanism/output/position_curve/):
  position_curve_per_config.csv   group, model, dataset, config, position, n_total,
                                  n_persistent, frac_persistent
  position_curve_compact.pdf      one panel per dataset, one line per model

Usage:
    python3 12_build_position_curve_compact.py
    python3 12_build_position_curve_compact.py --config ../../config_test.yaml
    python3 12_build_position_curve_compact.py --force          # recompute the CSV too
    python3 12_build_position_curve_compact.py --replot         # reuse the CSV, redraw only
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                              # noqa: E402
from common import parallel                                      # noqa: E402
from common import pyenv                                         # noqa: E402
from common import skip                                          # noqa: E402


def _bind_paths(cfg) -> None:
    """Input/output locations under cfg.paths["rq{1,2,3}_out_dir"] (ecir_paper/<rq>/output
    with config.yaml, <rq>/output_test with config_test.yaml). Called once at import with the
    default config and again in main() with the --config actually used."""
    global OUT_DIR
    OUT_DIR = cfg.out_dir("rq2") / "position_curve"


_bind_paths(cfgmod.load())

TEXTWIDTH_IN = 4.8  # LNCS \textwidth (122 mm)
MODEL_COLORS = {"BPR": "#1f77b4", "NeuMF": "#ff7f0e", "SASRec": "#2ca02c", "BERT4Rec": "#d62728"}


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam"}.get(dataset, dataset)


def _discover_configs(gdir: Path) -> list:
    return sorted(d.name for d in gdir.iterdir() if d.is_dir() and any(d.glob("recs_*.csv")))


def _seed_files(cdir: Path, config: str) -> dict:
    seeds = {}
    for f in sorted(cdir.glob(f"recs_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def _config_position_counts(payload: tuple) -> list:
    """One (group, config) -> [row per position]. X[u, s, p] = int code of the item user u
    received at position p under seed s (-1 = missing). An occurrence is persistent iff the
    same item appears anywhere in the same user's list under at least one OTHER seed (lists
    hold distinct items, so this is exactly count >= 2)."""
    import numpy as np
    import pandas as pd

    gdir, model, dataset, config, k = payload
    files = _seed_files(gdir / config, config)
    if len(files) < 2:
        return []
    frames = {}
    for s, f in files.items():
        df = pd.read_csv(f, dtype=str).set_index("user_id")
        frames[s] = df[[c for c in df.columns][:k]]
    seeds = sorted(frames)
    common = frames[seeds[0]].index
    for s in seeds[1:]:
        common = common.intersection(frames[s].index)
    common = common.sort_values()
    raw = np.stack([frames[s].loc[common].to_numpy() for s in seeds], axis=1)  # (U, S, k)
    flat = pd.Series(raw.ravel())
    codes, _ = pd.factorize(flat, use_na_sentinel=True)                          # NaN -> -1
    X = codes.reshape(raw.shape).astype(np.int64)
    del raw, flat, frames

    n_users, n_seeds, kk = X.shape
    persistent = np.zeros((n_users, n_seeds, kk), dtype=bool)
    for s in range(n_seeds):
        for s2 in range(n_seeds):
            if s2 == s:
                continue
            # (U, k, 1) == (U, 1, k) -> item at (s, p) present anywhere in list s2
            persistent[:, s, :] |= (X[:, s, :, None] == X[:, s2, None, :]).any(axis=2)
    valid = X >= 0
    persistent &= valid
    n_total = valid.sum(axis=(0, 1))
    n_persist = persistent.sum(axis=(0, 1))
    rows = []
    for p in range(kk):
        tot = int(n_total[p])
        rows.append({"group": gdir.name, "model": model, "dataset": dataset, "config": config,
                     "position": p + 1, "n_total": tot, "n_persistent": int(n_persist[p]),
                     "frac_persistent": (int(n_persist[p]) / tot) if tot else float("nan")})
    return rows


def _build_figure(rows: list, models: list, datasets: list, out_path: Path) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, len(datasets), figsize=(TEXTWIDTH_IN, 1.62), sharey=True)
    for ax, dataset in zip(axes, datasets):
        for model in models:
            sub = [r for r in rows if r["model"] == model and r["dataset"] == dataset]
            if not sub:
                continue
            positions = sorted({int(r["position"]) for r in sub})
            vals = [[float(r["frac_persistent"]) for r in sub if int(r["position"]) == p]
                    for p in positions]
            mean = np.array([np.nanmean(v) for v in vals])
            lo = np.array([np.nanmin(v) for v in vals])
            hi = np.array([np.nanmax(v) for v in vals])
            color = MODEL_COLORS.get(model)
            ax.fill_between(positions, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(positions, mean, marker="o", markersize=2.2, linewidth=1.0, color=color,
                    label=model)
        ax.set_title(_stylize_dataset(dataset), pad=2)
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.6, 10.4)
        ax.set_xlabel("List position")
        ax.grid(axis="y", linewidth=0.35, alpha=0.6)
        ax.tick_params(length=2, pad=1.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Persistent share")
    axes[0].set_ylim(0, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figure from the existing CSV without recomputing it")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    _bind_paths(cfg)
    k = cfg.k or 10
    groups = cfgmod.discover_groups(cfg)
    models = list(dict.fromkeys(m for (m, _d, _p) in groups))
    datasets = list(dict.fromkeys(d for (_m, d, _p) in groups))
    csv_path = OUT_DIR / "position_curve_per_config.csv"
    fig_path = OUT_DIR / "position_curve_compact.pdf"
    if not args.replot and skip.already_done(csv_path, fig_path, force=args.force):
        print(f"12_build_position_curve_compact.py: already computed, skipping ({OUT_DIR})")
        return 0

    pyenv.ensure(["numpy", "pandas", "matplotlib"], cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot and csv_path.exists():
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
    else:
        results_dir = cfg.paths["results_dir"]
        payloads = []
        for (model, dataset, protocol) in groups:
            gdir = results_dir / cfgmod.group_name(model, dataset, protocol)
            payloads += [(gdir, model, dataset, c, k) for c in _discover_configs(gdir)]
        # Memory-bound (a Steam config holds 10 x 144k x k item codes plus the boolean mask),
        # so cap the pool well below nproc.
        cfg.runtime["threads"] = min(cfg.runtime.get("threads") or 8, 8)
        per_config = parallel.run_parallel(_config_position_counts, payloads, cfg,
                                           use_processes=True,
                                           desc="12_build_position_curve_compact.py: per-config scan")
        rows = [r for rs in per_config for r in rs]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {csv_path}")

    _build_figure(rows, models, datasets, fig_path)
    print(f"wrote {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
