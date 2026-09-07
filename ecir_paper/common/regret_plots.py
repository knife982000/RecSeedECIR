#!/usr/bin/env python3
"""ecir_paper/common/regret_plots.py — shared box+jittered-scatter figure builder for
rq3_distribution/scripts/01_build_segment_regret_figure.py (relative_regret_pct, %) and
05_build_segment_regret_abs_figure.py (absolute_regret, raw metric units). Same figure design
(one box+scatter panel per dataset + one pooled headline box plot across all groups) applied to
two different columns of the same regret_{metric-slug}.csv files -- factored out here instead
of duplicated in both scripts, since the only real difference between the two figure sets is
which column is read and how the axis is labeled.
"""

from __future__ import annotations

import csv
from pathlib import Path


def load_segment_values(analysis_per_group_dir: Path, group: str, segment_slug: str,
                        slug: str, column: str) -> list:
    src = analysis_per_group_dir / group / segment_slug / f"regret_{slug}.csv"
    if not src.exists():
        return []
    with open(src, newline="") as f:
        return [float(r[column]) for r in csv.DictReader(f)]


def write_means_csv(path: Path, groups: list, by_group_seg: dict, seg_slugs: list,
                    segments: dict, group_name_fn, mean_field: str) -> None:
    import csv as _csv
    rows = []
    for (model, dataset, protocol) in groups:
        group = group_name_fn(model, dataset, protocol)
        for seg in seg_slugs:
            vals = by_group_seg.get((group, seg), [])
            rows.append({
                "group": group, "model": model, "dataset": dataset, "segment": seg,
                "segment_label": segments[seg], "n_seeds": len(vals),
                mean_field: (sum(vals) / len(vals)) if vals else float("nan"),
            })
    with open(path, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_figures(groups: list, datasets_in_order: list, by_group_seg: dict,
                  seg_slugs: list, segments: dict, out_dir: Path, file_stub: str,
                  panel_y_label: str, panel_title: str, pooled_y_label: str,
                  pooled_title: str, group_name_fn, stylize_dataset) -> list:
    """Writes {file_stub}_{dataset}.pdf (one per dataset, box+jittered-scatter,
    one box per segment per model) and {file_stub}_pooled.pdf (one box per
    segment, pooling every seed-level value across all groups). Returns the
    list of written Paths."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"niche": "#D9534F", "diverse": "#5BC0DE", "blockbuster_focused": "#5CB85C"}
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n_seg = len(seg_slugs)
    width = 0.8 / n_seg
    rng = np.random.default_rng(0)
    written = []

    for dataset in datasets_in_order:
        models_in_dataset = [m for (m, d, p) in groups if d == dataset]
        n_models = len(models_in_dataset)
        x = np.arange(n_models)

        fig, ax = plt.subplots(figsize=(max(6.8, 1.5 * n_models), 4.4))
        for si, seg in enumerate(seg_slugs):
            offset = (si - (n_seg - 1) / 2) * width
            positions = x + offset
            color = colors.get(seg, default_colors[si % len(default_colors)])
            box_data = []
            for m in models_in_dataset:
                protocol = next(p for (mm, dd, p) in groups if mm == m and dd == dataset)
                box_data.append(by_group_seg.get((group_name_fn(m, dataset, protocol), seg), []))
            ax.boxplot(box_data, positions=positions, widths=width * 0.85,
                      patch_artist=True, manage_ticks=False,
                      boxprops=dict(facecolor=(*matplotlib.colors.to_rgb(color), 0.30),
                                   linewidth=0.7),
                      medianprops=dict(color=color, linewidth=1.2),
                      whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6),
                      flierprops=dict(marker="", linestyle="none"))
            for pos, vals in zip(positions, box_data):
                if not vals:
                    continue
                jitter = rng.uniform(-width * 0.3, width * 0.3, size=len(vals))
                ax.scatter(np.full(len(vals), pos) + jitter, vals, s=8, alpha=0.7,
                          color=color, zorder=3, linewidths=0)
            # One legend proxy per segment (boxplot itself doesn't register a
            # legend-friendly handle the way ax.bar's `label=` does).
            ax.plot([], [], color=color, linewidth=6, alpha=0.5, label=segments[seg])

        ax.set_xticks(x)
        ax.set_xticklabels(models_in_dataset, fontsize=9)
        ax.set_xlim(-0.6, n_models - 0.4)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax.set_ylabel(panel_y_label)
        ax.set_title(f"{panel_title} — {stylize_dataset(dataset)}")
        ax.legend(title="Segment", fontsize=8, title_fontsize=8)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        dpath = out_dir / f"{file_stub}_{dataset}.pdf"
        fig.savefig(dpath)
        plt.close(fig)
        written.append(dpath)

    # ---- pooled box plot, one box per segment ----
    # Wide enough for the 3 segment labels (the longest, "Blockbuster-focused",
    # doesn't fit in a narrow panel without either rotation or real width) and
    # for the title to not clip at the canvas edge.
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    pooled = []
    for seg in seg_slugs:
        vals = []
        for (m, d, p) in groups:
            vals.extend(by_group_seg.get((group_name_fn(m, d, p), seg), []))
        pooled.append(vals)
    bp = ax.boxplot(pooled, tick_labels=[segments[s] for s in seg_slugs],
                    patch_artist=True, widths=0.6)
    for patch, seg in zip(bp["boxes"], seg_slugs):
        patch.set_facecolor(colors.get(seg, "#CCCCCC"))
        patch.set_alpha(0.7)
    ax.set_ylabel(pooled_y_label)
    ax.set_title(pooled_title)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    ppath = out_dir / f"{file_stub}_pooled.pdf"
    fig.savefig(ppath)
    plt.close(fig)
    written.append(ppath)

    return written
