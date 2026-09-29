#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/08_build_val_test_seed_figure.py — per-seed validation vs.
test metric, visualized directly rather than only through the aggregate cross-regret statistics
04_build_regret_tables.py/06_copy_cross_test_summary.py already report. For each hyperparameter
config, draws a Val/Test box-and-whisker pair (distribution of cfg.metrics.primary across the
group's 10 model seeds) with individual seed points overlaid, connected by a line from each
seed's Val point to its own Test point -- so both the val->test generalization gap (every line's
slope) and the seed-ranking (in)stability across the split (crossing lines) are visible in one
figure, at the individual-seed level.

One figure per (model, dataset) group -- a single panel each, not small multiples, so the
dataset/model identity lives entirely in the filename rather than in an on-figure title (no
title is drawn on the plot itself; a caption in the paper is expected to name the group). Each
figure's x-axis holds that group's whole hyperparameter grid, one Val/Test pair per config; a
config's own name is compressed to a short two-line label (first embedded number, then any
remaining numbers joined by ';') rather than the raw config string, e.g. "mfemb128_mlp256x128"
-> "128\\n256;128", BPR's single-number "emb32" -> just "32".

Reads results/{group}/{config}/summary_{config}.jsonl directly (one JSON record per seed,
written by run_seeds.py; each record already carries both best_valid_result and test_result,
so no other pipeline module needs touching for this). Per-group loading runs across a thread
pool (common/parallel.py) -- small file reads, not CPU-bound, same reasoning
04_build_regret_tables.py's own docstring gives for using threads over processes here.

Also quantifies what the figure shows visually as crossing lines: for each config, the
fraction of seed PAIRS whose relative order on Val disagrees with their relative order on Test
(a discordant-pair/Kendall-tau-style count -- exact ties on either side excluded from both the
numerator and denominator, out of the C(10,2)=45 seed pairs per config), averaged across a
group's configs into one crossing percentage per group. 0% would mean Val perfectly preserves
the Test seed ranking; 50% is chance level.

Produces BOTH a multi-panel and a single-panel version of the same underlying figure, per
model: the multi-panel version (one panel per dataset, dataset name drawn as each panel's
title) for a compact overview per model, and single-panel versions (one per (model, dataset)
group, untitled -- the group identity lives only in the filename) for cases needing one group's
figure in isolation (e.g. a paper figure sized to a single column).

Output:
  val_test_seed_{model}.pdf             multi-panel: one figure per model, one titled panel
                                        per dataset
  val_test_seed_{model}_{dataset}.pdf   single-panel: one untitled figure per (model, dataset)
                                        group
  val_test_crossing.csv                 one row per group: n_configs, mean_crossing_pct (above)

Usage:
    python3 08_build_val_test_seed_figure.py
    python3 08_build_val_test_seed_figure.py --config ../../config_test.yaml   # 1 group, quick
    python3 08_build_val_test_seed_figure.py --force
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import pyenv                                       # noqa: E402
from common import skip                                        # noqa: E402


def _stylize_dataset(dataset: str) -> str:
    return {"ml-1m": "ML-1M", "ml-20m": "ML-20M", "Amazon-All-Beauty": "Amazon",
            "steam-merged": "Steam", "gowalla-merged": "Gowalla"}.get(dataset, dataset)


def _config_label(config: str) -> str:
    """First embedded number on its own line; any remaining numbers joined by ';' on a
    second line. A single-number config (BPR) collapses to just that number."""
    nums = re.findall(r"\d+", config)
    if not nums:
        return config
    if len(nums) == 1:
        return nums[0]
    return f"{nums[0]}\n{';'.join(nums[1:])}"


def _config_sort_key(config: str) -> tuple:
    """Ascending by embedded numbers: first number, tie-break by second, then third --
    plain sorted() on the raw string is wrong here (e.g. "hid256..." < "hid64..." lexically,
    since '2' < '6' as characters). Tuple comparison does exactly first/second/third
    tie-breaking natively."""
    return tuple(int(n) for n in re.findall(r"\d+", config))


def _discover_configs(gdir: Path) -> list:
    if not gdir.is_dir():
        return []
    names = [d.name for d in gdir.iterdir() if d.is_dir() and any(d.glob("summary_*.jsonl"))]
    return sorted(names, key=_config_sort_key)


def _load_config_val_test(gdir: Path, config: str, metric: str) -> dict:
    """-> {model_seed: (val, test)} for one config, from its summary_*.jsonl."""
    f = gdir / config / f"summary_{config}.jsonl"
    if not f.exists():
        return {}
    out = {}
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            seed = rec["model_seed"]
            val = rec.get("best_valid_result", {}).get(metric)
            test = rec.get("test_result", {}).get(metric)
            if val is not None and test is not None:
                out[seed] = (val, test)
    return out


def _config_crossing_frac(vt: dict) -> tuple:
    """Fraction (0..1) of seed pairs whose relative Val order disagrees with their relative
    Test order -- the "percentage of cross lines" the figure shows visually as line crossings
    within one config's Val/Test pair. Exact ties on either side are excluded from both the
    numerator and denominator (ambiguous relative order). Returns (frac, n_comparable_pairs)."""
    seeds = sorted(vt)
    n_pairs, n_discordant = 0, 0
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            val_i, test_i = vt[seeds[i]]
            val_j, test_j = vt[seeds[j]]
            if val_i == val_j or test_i == test_j:
                continue
            n_pairs += 1
            if (val_i > val_j) != (test_i > test_j):
                n_discordant += 1
    return (n_discordant / n_pairs if n_pairs else float("nan")), n_pairs


def _load_group(payload: tuple):
    """Module-level (picklable/threadable) worker: one group, all its configs' val/test data,
    plus that group's mean crossing fraction across configs."""
    results_dir, model, dataset, protocol, metric = payload
    group = cfgmod.group_name(model, dataset, protocol)
    gdir = results_dir / group
    configs = _discover_configs(gdir)
    per_config = {c: _load_config_val_test(gdir, c, metric) for c in configs}

    fracs = []
    for c in configs:
        frac, n_pairs = _config_crossing_frac(per_config[c])
        if frac == frac:
            fracs.append(frac)
    mean_crossing_pct = (sum(fracs) / len(fracs) * 100) if fracs else float("nan")

    crossing_row = {"group": group, "model": model, "dataset": dataset,
                    "n_configs": len(configs), "mean_crossing_pct": mean_crossing_pct}
    return (model, dataset), configs, per_config, crossing_row


def _rank_jitter(values, spread: float):
    """Deterministic jitter: offsets are evenly spaced across [-spread, spread], assigned by
    each value's own rank (ascending) among its group -- unlike random jitter, this guarantees
    the full available width is used every time rather than leaving it to chance whether points
    happen to cluster. Returns offsets in the SAME order as `values` (not sorted)."""
    import numpy as np
    n = len(values)
    if n <= 1:
        return np.zeros(n)
    order = np.argsort(values)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    lanes = np.linspace(-spread, spread, n)
    return lanes[ranks]


def _draw_group_panel(ax, configs: list, per_config: dict, rng) -> None:
    group_gap = 1.1
    pair_width = 1.8
    x = 0.0
    xticks, xticklabels = [], []
    val_color, test_color = "#e07b39", "#3f7cac"

    for config in configs:
        vt = per_config[config]
        seeds = sorted(vt)
        if not seeds:
            continue
        vals = [vt[s][0] for s in seeds]
        tests = [vt[s][1] for s in seeds]

        x_val, x_test = x, x + pair_width

        # Same jitter used for a seed's scatter point AND its line endpoint, on each side --
        # this is what keeps the connecting line visually anchored to the actual dot (an
        # earlier version of this figure jittered the points but drew lines from the
        # un-jittered box-center x, producing a visible line/point misalignment). Rank-based
        # (not random) so the jitter band's width is always fully used -- random jitter can by
        # chance cluster several points together even when there's room to spread them.
        jitter_v = _rank_jitter(vals, 0.24)
        jitter_t = _rank_jitter(tests, 0.24)
        xv = x_val + jitter_v
        xt = x_test + jitter_t

        for i in range(len(seeds)):
            ax.plot([xv[i], xt[i]], [vals[i], tests[i]], color="0.55", alpha=0.35,
                    linewidth=0.5, zorder=1)

        bp = ax.boxplot([vals, tests], positions=[x_val, x_test], widths=0.6,
                        patch_artist=True, showfliers=False, zorder=2)
        for patch, color in zip(bp["boxes"], (val_color, test_color)):
            patch.set_facecolor(color)
            patch.set_alpha(0.30)
            patch.set_edgecolor("black")
            patch.set_linewidth(1.1)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.6)
        for whisker in bp["whiskers"] + bp["caps"]:
            whisker.set_linewidth(1.0)
            whisker.set_color("0.2")

        ax.scatter(xv, vals, color=val_color, s=6, alpha=0.85, zorder=3,
                  edgecolor="white", linewidth=0.3)
        ax.scatter(xt, tests, color=test_color, s=6, alpha=0.85, zorder=3,
                  edgecolor="white", linewidth=0.3)

        xticks.append((x_val + x_test) / 2)
        xticklabels.append(_config_label(config))
        x = x_test + group_gap

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)


def _build_single_figure(configs: list, per_config: dict, metric: str, out_path: Path) -> None:
    """One (model, dataset) group -> one untitled, single-panel figure. The group's identity
    (model, dataset) is conveyed only by out_path's filename, never drawn on the plot -- see
    module docstring."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    rng = np.random.default_rng(0)  # fixed seed: reruns reproduce the same jitter/figure

    _draw_group_panel(ax, configs, per_config, rng)
    ax.set_ylabel(metric, fontsize=9)

    val_color, test_color = "#e07b39", "#3f7cac"
    ax.legend(handles=[Patch(facecolor=val_color, alpha=0.35, label="Val"),
                       Patch(facecolor=test_color, alpha=0.35, label="Test")],
             loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _build_model_figure(model: str, datasets: list, loaded: dict, metric: str,
                        out_path: Path) -> None:
    """One model -> one figure, one panel per dataset, each panel titled with the dataset
    name (unlike _build_single_figure, which draws no title at all)."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.8), squeeze=False)
    rng = np.random.default_rng(0)  # fixed seed: reruns reproduce the same jitter/figure

    for j, dataset in enumerate(datasets):
        ax = axes[0][j]
        entry = loaded.get((model, dataset))
        if not entry or not entry[0]:
            ax.axis("off")
            continue
        configs, per_config = entry
        _draw_group_panel(ax, configs, per_config, rng)
        ax.set_title(_stylize_dataset(dataset), fontsize=10)
        if j == 0:
            ax.set_ylabel(metric, fontsize=9)

    val_color, test_color = "#e07b39", "#3f7cac"
    fig.legend(handles=[Patch(facecolor=val_color, alpha=0.35, label="Val"),
                        Patch(facecolor=test_color, alpha=0.35, label="Test")],
              loc="upper right", fontsize=9, bbox_to_anchor=(0.995, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    metric = cfg.metrics.get("primary", "ndcg@10")
    models = list(dict.fromkeys(cfg.coverage.get("models") or []))
    datasets = list(dict.fromkeys(cfg.coverage.get("datasets") or []))
    protocol = cfg.coverage["protocol"]
    if not models or not datasets:
        raise SystemExit(f"08_build_val_test_seed_figure.py: coverage.models/datasets empty "
                          f"in {cfg.config_path}")

    out_dir = cfg.out_dir("rq1", "val_test_seed")
    csv_path = out_dir / "val_test_crossing.csv"
    out_paths = ([out_dir / f"val_test_seed_{model}.pdf" for model in models]
                + [out_dir / f"val_test_seed_{model}_{dataset}.pdf"
                   for model in models for dataset in datasets]
                + [csv_path])
    if skip.already_done(*out_paths, force=args.force):
        print(f"08_build_val_test_seed_figure.py: already computed, skipping ({out_dir})")
        return 0

    pyenv.ensure(["numpy", "matplotlib"], cfg)

    results_dir = cfg.paths["results_dir"]
    payloads = [(results_dir, model, dataset, protocol, metric)
               for model in models for dataset in datasets]
    loaded_list = parallel.run_parallel(_load_group, payloads, cfg, use_processes=False,
                                        desc="08_build_val_test_seed_figure.py: per-group jsonl scan")
    loaded = {key: (configs, per_config) for key, configs, per_config, _ in loaded_list}
    crossing_rows = [row for *_ignore, row in loaded_list]

    out_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        out_path = out_dir / f"val_test_seed_{model}.pdf"
        _build_model_figure(model, datasets, loaded, metric, out_path)
        print(f"wrote {out_path}")

        for dataset in datasets:
            entry = loaded.get((model, dataset))
            if not entry or not entry[0]:
                continue
            configs, per_config = entry
            single_path = out_dir / f"val_test_seed_{model}_{dataset}.pdf"
            _build_single_figure(configs, per_config, metric, single_path)
            print(f"wrote {single_path}")

    import csv
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crossing_rows[0].keys()))
        w.writeheader()
        w.writerows(crossing_rows)
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
