#!/usr/bin/env python3
"""ecir_paper/build_paper_assets.py — collects every figure, table and in-text number of the
paper (paper/main.tex) from the outputs of the rq*/scripts/ pipeline, in the paper's own layout,
and optionally checks them against a paper directory.

Run after rq1_generality, rq2_mechanism and rq3_distribution's run_all.sh (in that order).

Output (ecir_paper/paper_assets/, or --out):
  figures/...           the PDFs included by main.tex, at the same relative paths as in paper/
  tables/*.tex          the five tables input by main.tex, written in the paper's format:
    datasets.tex                  Table 1  <- rq1 01 sparsity/sparsity_per_dataset.csv
    rq1_pairs.tex                 Table 2  <- rq1 17 rq1_inference/pair_summary.csv,
                                              rq1 11 seed_means/regret_matrix.csv (winners),
                                              rq1 23 absolute/absolute_ndcg.csv (mean NDCG@10)
    rq2_tests.tex                 Table 3  <- rq2 15 rq2_tests/rq2_tests.csv
    crossregret_seed_general.tex  Table 4  <- rq3 06 segment_crossregret/segment_crossregret_pooled.csv
    rq3_hypothesis.tex            Table 5  <- rq3 09 segment_trend_tests/segment_trend_pairwise.csv
  numbers.csv           the numbers quoted in the text: key, value, source

With --check PAPER_DIR, every table is compared with PAPER_DIR/tables/ (LaTeX comment lines and
all whitespace ignored) and every figure with PAPER_DIR/figures/ (PDF creation/modification dates
ignored); the differences are printed and the exit status is 1 if there are any.

Usage:
    python3 build_paper_assets.py
    python3 build_paper_assets.py --check ../paper
"""

from __future__ import annotations

import argparse
import csv
import difflib
import math
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # ecir_paper/
from common import config as cfgmod                       # noqa: E402

DATASETS = [("ml-1m", "ML-1M"), ("steam-merged", "Steam"), ("Amazon-All-Beauty", "Amazon")]
MODELS = ["BPR", "NeuMF", "SASRec", "BERT4Rec"]
DS_LABEL = dict(DATASETS)

# paper path -> (rq, path under that rq's output dir)
FIGURES = {
    "figures/rq1_generality/anatomy_BERT4Rec_ml-1m_a.pdf":
        ("rq1", "group_anatomy/anatomy_BERT4Rec_ml-1m_a.pdf"),
    "figures/rq1_generality/anatomy_BERT4Rec_ml-1m_b.pdf":
        ("rq1", "group_anatomy/anatomy_BERT4Rec_ml-1m_b.pdf"),
    "figures/rq1_generality/agreement/list_agreement_overview.pdf":
        ("rq1", "list_agreement_overview/list_agreement_overview.pdf"),
    "figures/rq2_mechanics/position_recurrence.pdf":
        ("rq2", "position_figure/position_recurrence.pdf"),
    "figures/rq3_diversity/segment_crossregret_grouped.pdf":
        ("rq3", "segment_crossregret/segment_crossregret_grouped.pdf"),
    "figures/rq3_diversity/segment_trend_grouped.pdf":
        ("rq3", "segment_trend_tests/segment_trend_grouped.pdf"),
}


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def by_pair(rows: list[dict]) -> dict:
    return {(r["model"], r["dataset"]): r for r in rows}


def fnum(x) -> float:
    return float("nan") if x in ("", None) else float(x)


def sci(p: float, digits: int = 1) -> str:
    """$8.9\\times10^{-9}$"""
    mant, exp = f"{p:.{digits}e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def signed(x: float) -> str:
    """\\phantom{$-$}0.88 / $-$0.51 (keeps the columns aligned)."""
    return f"\\phantom{{$-$}}{x:.2f}" if x >= 0 else f"$-${-x:.2f}"


# ---------------------------------------------------------------------------------------------
# tables

def table_datasets(cfg) -> str:
    rows = {r["dataset"]: r for r in read_csv(cfg.out_dir("rq1", "sparsity", "sparsity_per_dataset.csv"))}
    out = ["% Table 1 -- built by ecir_paper/build_paper_assets.py from "
           "rq1_generality/output/sparsity/sparsity_per_dataset.csv",
           "\\begin{tabular}{lccccc}", "\\toprule",
           "\\textbf{Dataset} & \\textbf{Users} & \\textbf{Items} & \\textbf{Most Pop. Item} & "
           "\\textbf{Most Active User} & \\textbf{Density} \\\\ \\midrule"]
    for i, (ds, label) in enumerate(DATASETS):
        r = rows[ds]
        pct = float(r["density"]) * 100
        dens = f"${pct:.4f}\\%$" if pct >= 0.01 else sci(pct, 2)[:-1] + "\\%$"
        end = " \\\\ \\bottomrule" if i == len(DATASETS) - 1 else " \\\\"
        out.append(f"{label} & {int(r['n_users']):,} & {int(r['n_items']):,} & "
                   f"{int(r['max_item_interactions']):,} & {int(r['max_user_interactions']):,} & "
                   f"{dens}{end}")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def winners(cfg) -> dict:
    """(model, dataset) -> (distinct validation winners, share of seeds of the most frequent one)."""
    per = {}
    for r in read_csv(cfg.out_dir("rq1", "seed_means", "regret_matrix.csv")):
        if r["sel_seed"] == r["eval_seed"]:
            per.setdefault((r["model"], r["dataset"]), []).append(r["chosen_config"])
    return {k: (len(set(v)), 100 * Counter(v).most_common(1)[0][1] / len(v)) for k, v in per.items()}


def table_rq1_pairs(cfg) -> str:
    pairs = by_pair(read_csv(cfg.out_dir("rq1", "rq1_inference", "pair_summary.csv")))
    absolute = by_pair(read_csv(cfg.out_dir("rq1", "absolute", "absolute_ndcg.csv")))
    win = winners(cfg)
    cols = [(m, ds) for ds, _ in DATASETS for m in MODELS]

    def row(label: str, cells: list[str]) -> str:
        return f"{label} & " + " & ".join(cells) + " \\\\"

    def pfmt(p: float) -> str:
        if math.isnan(p):
            return "--"
        return f"{p:.3f}" + ("$^*$" if p < cfg.thresholds["alpha"] else "")

    rot = lambda m, last: (f"\\multicolumn{{1}}{{c|}}{{\\rotatebox{{90}}{{{m}}}}}" if last
                           else f"\\multicolumn{{1}}{{c}}{{\\rotatebox{{90}}{{{m}}}}}")
    model_hdr = []
    for j, (ds, _) in enumerate(DATASETS):
        for i, m in enumerate(MODELS):
            model_hdr.append(rot(m, i == len(MODELS) - 1 and j < len(DATASETS) - 1))
    ds_hdr = [f"\\multicolumn{{4}}{{c{'|' if j < len(DATASETS) - 1 else ''}}}{{{lab}}}"
              for j, (_, lab) in enumerate(DATASETS)]
    out = [
        "% Table 2 -- built by ecir_paper/build_paper_assets.py from rq1_generality/output/"
        "rq1_inference/pair_summary.csv, seed_means/regret_matrix.csv and absolute/absolute_ndcg.csv",
        "\\begin{tabular}{cl|cccc|cccc|cccc}", "\\toprule",
        row("\\multicolumn{2}{c|}{Dataset}", ds_hdr),
        row("\\multicolumn{2}{c|}{Model}", model_hdr),
        "\\midrule",
        row("\\multicolumn{2}{c|}{$|C|$}", [pairs[c]["n_configs"] for c in cols]),
        "\\midrule",
        row("\\multicolumn{2}{c|}{Mean NDCG@10}",
            [f"{float(absolute[c]['selected_mean']):.3f}" for c in cols]),
        "\\midrule",
        row("\\multirow{2}{*}{Winners} & distinct", [str(win[c][0]) for c in cols]),
        row(" & top", [f"{win[c][1]:.0f}\\%" for c in cols]),
        "\\midrule",
        row("\\multirow{2}{*}{$\\mathit{rcreg}$ (\\%)} & same",
            [f"{float(pairs[c]['same_rel']):.2f}" for c in cols]),
        row(" & cross", [f"{float(pairs[c]['cross_rel']):.2f}" for c in cols]),
        "\\midrule",
        row("\\multicolumn{2}{c|}{$p$ (Holm)}", [pfmt(fnum(pairs[c]["perm_p_rel_holm"])) for c in cols]),
        "\\bottomrule", "\\end{tabular}",
    ]
    return "\n".join(out) + "\n"


def table_rq2_tests(cfg) -> str:
    rows = by_pair(read_csv(cfg.out_dir("rq2", "rq2_tests", "rq2_tests.csv")))
    mark = {"supported": "$^{+}$", "reversed": "$^{-}$"}
    out = ["% Table 3 -- built by ecir_paper/build_paper_assets.py from "
           "rq2_mechanism/output/rq2_tests/rq2_tests.csv",
           "\\begin{tabular}{@{}ll r r r r@{}}", "\\toprule",
           " & & \\cref{hyp:rq2_h1} & \\multicolumn{2}{c}{\\cref{hyp:rq2_h9}} & Size vs.\\ \\\\",
           "\\cmidrule(lr){3-3} \\cmidrule(lr){4-5}",
           "Model & Dataset & $r_{rb}$ & $\\rho$ & partial $\\rho$ & rec.\\ pop.\\ $\\rho$ \\\\",
           "\\midrule"]
    for i, m in enumerate(MODELS):
        if i:
            out.append("\\addlinespace[2pt]")
        for j, (ds, label) in enumerate(DATASETS):
            r = rows[(m, ds)]
            rho = signed(float(r["hyp5_rho"])) + mark.get(r["hyp5_class"], "$^{\\phantom{+}}$")
            out.append(f"{m if j == 0 else ''} & {label} & {signed(float(r['hyp2_rb']))} & {rho} & "
                       f"{signed(float(r['hyp5_partial_given_recpop']))} & "
                       f"{signed(float(r['size_recpop_rho']))} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def table_crossregret(cfg) -> str:
    rows = {r["segment"]: r for r in read_csv(
        cfg.out_dir("rq3", "segment_crossregret", "segment_crossregret_pooled.csv"))}
    out = ["% Table 4 -- built by ecir_paper/build_paper_assets.py from "
           "rq3_distribution/output/segment_crossregret/segment_crossregret_pooled.csv",
           "\\begin{tabular}{lcccc}", "\\toprule",
           "\\textbf{User group} & \\textbf{Same Seed $r_{creg}$} & \\textbf{Avg. Cross Seed $r_{creg}$} & "
           "\\textbf{Rank-Biserial} & \\textbf{$p-value$} \\\\ \\midrule"]
    order = ["general", "blockbuster_focused", "diverse", "niche"]
    for i, seg in enumerate(order):
        r = rows[seg]
        end = " \\\\ \\bottomrule" if i == len(order) - 1 else " \\\\"
        out.append(f"{r['segment_label']} & {float(r['mean_diag_rel_pct']):.2f} & "
                   f"{float(r['mean_offdiag_rel_pct']):.2f} & {float(r['rank_biserial_rel_pct']):.2f} & "
                   f"{sci(float(r['p_rel_pct']))}{end}")
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


def table_rq3_hypothesis(cfg) -> str:
    rows = read_csv(cfg.out_dir("rq3", "segment_trend_tests", "segment_trend_pairwise.csv"))
    comps = ["Blockbuster-focused > Diverse", "Diverse > Niche", "Blockbuster-focused > Niche"]

    def cells(hyp: str) -> str:
        sel = {r["sub_hypothesis"]: r for r in rows if r["hypothesis"] == hyp}
        return " & ".join(f"${float(sel[c]['rank_biserial']):+.3f}"
                          f"{'*' if float(sel[c]['p_wilcoxon_holm']) < 0.001 else ''}$" for c in comps)

    out = ["% Table 5 -- built by ecir_paper/build_paper_assets.py from "
           "rq3_distribution/output/segment_trend_tests/segment_trend_pairwise.csv",
           "\\begin{tabular}{@{}l c c c@{}}", "\\toprule",
           "\\multirow{2}{*}{Hypothesis} & \\multicolumn{1}{c}{Blockbuster-focused vs.\\ Diverse} & "
           "\\multicolumn{1}{c}{Diverse vs.\\ Niche} & \\multicolumn{1}{c}{Blockbuster-focused vs.\\ Niche} \\\\",
           "\\cmidrule(lr){2-2} \\cmidrule(lr){3-3} \\cmidrule(lr){4-4}",
           " & $r_{rb}$ & $r_{rb}$ & $r_{rb}$ \\\\", "\\midrule",
           f"\\cref{{hyp:profile_stability}}: Jaccard@10 & {cells('H2_jaccard_stability')} \\\\",
           f"\\cref{{hyp:profile_stability}}: AO@10 & {cells('H3_ao_stability')} \\\\",
           "\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


TABLES = {
    "datasets.tex": table_datasets,
    "rq1_pairs.tex": table_rq1_pairs,
    "rq2_tests.tex": table_rq2_tests,
    "crossregret_seed_general.tex": table_crossregret,
    "rq3_hypothesis.tex": table_rq3_hypothesis,
}


# ---------------------------------------------------------------------------------------------
# in-text numbers

def numbers(cfg) -> list[tuple[str, str, str]]:
    out = []

    def add(key, value, source):
        out.append((key, value if isinstance(value, str) else f"{value:.4g}", source))

    # RQ1: worked example (Sec. 4, Fig. 1)
    src = "rq1 rq1_inference/pair_summary.csv"
    pairs = by_pair(read_csv(cfg.out_dir("rq1", "rq1_inference", "pair_summary.csv")))
    add("BERT4Rec/ML-1M: share of test variance explained by the configuration (ICC)",
        float(pairs[("BERT4Rec", "ml-1m")]["icc_test"]), src)
    rm = read_csv(cfg.out_dir("rq1", "seed_means", "regret_matrix.csv"))
    b4 = [r for r in rm if r["model"] == "BERT4Rec" and r["dataset"] == "ml-1m"]
    wins = Counter(r["chosen_config"] for r in b4 if r["sel_seed"] == r["eval_seed"])
    add("BERT4Rec/ML-1M: validation wins per configuration",
        ", ".join(f"{c}={n}" for c, n in wins.most_common()), "rq1 seed_means/regret_matrix.csv")
    add("BERT4Rec/ML-1M: max relative regret (%)", max(float(r["regret_rel_pct"]) for r in b4),
        "rq1 seed_means/regret_matrix.csv")
    same = [float(r["regret_rel_pct"]) for r in rm if r["sel_seed"] == r["eval_seed"]]
    cross = [float(r["regret_rel_pct"]) for r in rm if r["sel_seed"] != r["eval_seed"]]
    add("pooled same-seed relative regret (%)", statistics.mean(same), "rq1 seed_means/regret_matrix.csv")
    add("pooled cross-seed relative regret (%)", statistics.mean(cross), "rq1 seed_means/regret_matrix.csv")
    untied = [r for r in pairs.values() if r["tied"] != "True"]
    add("pairs with cross > same (of non-tied)",
        f"{sum(float(r['cross_rel']) > float(r['same_rel']) for r in untied)} of {len(untied)}", src)
    add("pairs with permutation p < alpha (uncorrected)",
        sum(fnum(r["perm_p_rel"]) < cfg.thresholds["alpha"] for r in untied), src)
    add("pairs with permutation p < alpha (Holm)",
        sum(fnum(r["perm_p_rel_holm"]) < cfg.thresholds["alpha"] for r in untied), src)

    # RQ1: multi-seed selection (rule 1: best mean validation NDCG@10 over all ten seeds)
    src = "rq1 allseed_selection/allseed_selection_summary.csv"
    rows = read_csv(cfg.out_dir("rq1", "allseed_selection", "allseed_selection_summary.csv"))
    for r in rows:
        if r["model"] == "all" and r["dataset"] != "all":
            add(f"{DS_LABEL[r['dataset']]}: same-seed -> multi-seed relative regret (%)",
                f"{float(r['same_seed_mean']):.2f} -> {float(r['regret_1_mean']):.2f}", src)
    for m, ds in [("BERT4Rec", "Amazon-All-Beauty"), ("NeuMF", "Amazon-All-Beauty")]:
        r = next(x for x in rows if x["model"] == m and x["dataset"] == ds)
        add(f"{m}/{DS_LABEL[ds]}: same-seed -> multi-seed relative regret (%)",
            f"{float(r['same_seed_mean']):.2f} -> {float(r['regret_1_mean']):.2f}", src)
    per_pair = [r for r in rows if r["model"] != "all" and float(r["diff_1"]) != 0]
    add("pairs (with a non-zero difference) where same-seed < multi-seed regret",
        f"{sum(float(r['diff_1']) < 0 for r in per_pair)} of {len(per_pair)}", src)
    add("pairs with a significant Welch test (uncorrected)",
        sum(r["significant_1"] == "True" for r in per_pair), src)

    # RQ1: list agreement (Fig. 2)
    src = "rq1 list_agreement_overview/list_agreement_pairs.csv"
    la = by_pair(read_csv(cfg.out_dir("rq1", "list_agreement_overview", "list_agreement_pairs.csv")))
    for m in ["BPR", "NeuMF", "BERT4Rec"]:
        add(f"{m}/Amazon: mean Jaccard@10 (%)", 100 * float(la[(m, "Amazon-All-Beauty")]["jac_mean"]), src)
    sim = cfg.paths["sim_analysis_dir"] / "NeuMF_Amazon-All-Beauty_to-user_8_1_1" / "summary_test.csv"
    if sim.exists():
        conf = {r["config"]: r for r in read_csv(sim)}
        for c in ["mfemb64_mlp64x32", "mfemb32_mlp128x64", "mfemb64_mlp128x64"]:
            add(f"NeuMF/Amazon {c}: Jaccard@10 mean +- SD over seed pairs (%)",
                f"{100 * float(conf[c]['mean_jaccard_mean']):.2f} +- {100 * float(conf[c]['mean_jaccard_std']):.2f}",
                "sim_analysis/NeuMF_Amazon-All-Beauty_to-user_8_1_1/summary_test.csv")

    # RQ2: position figure (Fig. 3)
    src = "rq2 position_figure/position_recurrence_summary.csv"
    pos = read_csv(cfg.out_dir("rq2", "position_figure", "position_recurrence_summary.csv"))
    rec = {(r["model"], r["dataset"], int(r["position"])): float(r["pairwise_mean"]) for r in pos}
    for p in (1, 10):
        v = [rec[(m, ds, p)] for m in MODELS for ds in ("ml-1m", "steam-merged")]
        add(f"ML-1M and Steam: recurrence at position {p} (min-max)", f"{min(v):.2f}-{max(v):.2f}", src)
    add("SASRec/Amazon: recurrence at position 1 -> 10",
        f"{rec[('SASRec', 'Amazon-All-Beauty', 1)]:.2f} -> {rec[('SASRec', 'Amazon-All-Beauty', 10)]:.2f}", src)
    src = "rq2 position_figure/agreement_by_pair.csv"
    agr = [r for r in read_csv(cfg.out_dir("rq2", "position_figure", "agreement_by_pair.csv"))
           if r["model"] in MODELS]
    add("pairs with overlap@1 < overlap@10",
        f"{sum(r['overlap1_below_overlap10'] == '1' for r in agr)} of {len(agr)}; exceptions: "
        + ", ".join(f"{r['model']}/{DS_LABEL[r['dataset']]}" for r in agr
                    if r["overlap1_below_overlap10"] != "1"), src)
    b = next(r for r in agr if r["model"] == "BPR" and r["dataset"] == "ml-1m")
    add("BPR/ML-1M: overlap@1 / overlap@10 (%)",
        f"{100 * float(b['overlap1']):.0f} / {100 * float(b['overlap10']):.0f}", src)

    # RQ2: hypotheses (Table 3 and text)
    src = "rq2 h4_rank_persistence/h4_summary.csv"
    h4 = read_csv(cfg.out_dir("rq2", "h4_rank_persistence", "h4_summary.csv"))
    add("rank hypothesis: min r_rb", min(float(r["rank_biserial"]) for r in h4), src)
    add("rank hypothesis: median positions gained (min-max over pairs)",
        f"{min(float(r['median_diff']) for r in h4):.1f}-{max(float(r['median_diff']) for r in h4):.1f}", src)
    src = "rq2 rq2_tests/rq2_tests.csv"
    t = read_csv(cfg.out_dir("rq2", "rq2_tests", "rq2_tests.csv"))
    sup = [r for r in t if r["hyp2_class"] == "supported"]
    add("popularity hypothesis: supported pairs, r_rb range",
        f"{len(sup)} of {len(t)}, {min(float(r['hyp2_rb']) for r in sup):.2f}-"
        f"{max(float(r['hyp2_rb']) for r in sup):.2f}", src)
    cls = Counter(r["hyp5_class"] for r in t)
    add("profile-size hypothesis: supported / reversed / inconclusive",
        f"{cls['supported']} / {cls['reversed']} / {cls['inconclusive']}", src)
    rev = [r for r in t if r["hyp5_class"] == "reversed"]
    add("profile-size hypothesis: reversed pairs, rho and partial rho",
        "; ".join(f"{r['model']}/{DS_LABEL[r['dataset']]} {float(r['hyp5_rho']):.2f} "
                  f"({float(r['hyp5_partial_given_recpop']):.2f})" for r in rev), src)
    sr = [float(r["size_recpop_rho"]) for r in t]
    add("size vs. recommended popularity: rho range, n negative, n |rho|>=0.1 with Holm p<alpha",
        f"{max(sr):.2f} to {min(sr):.2f}, {sum(x < 0 for x in sr)}, "
        f"{sum(float(r['size_recpop_rho']) <= -0.1 and float(r['size_recpop_p_holm']) < cfg.thresholds['alpha'] for r in t)}",
        src)

    # RQ3 (Table 4 text)
    src = "rq3 segment_crossregret/segment_crossregret_pooled.csv"
    seg = {r["segment"]: float(r["rank_biserial_rel_pct"]) for r in read_csv(
        cfg.out_dir("rq3", "segment_crossregret", "segment_crossregret_pooled.csv"))}
    groups = [v for k, v in seg.items() if k != "general"]
    add("groups: rank-biserial range", f"{min(groups):.3f}-{max(groups):.3f}", src)
    add("general population: rank-biserial", seg["general"], src)
    return out


# ---------------------------------------------------------------------------------------------
# check

def _norm_tex(text: str) -> list[str]:
    lines = [re.sub(r"(?<!\\)%.*", "", ln) for ln in text.splitlines()]
    lines = ["".join(ln.split()) for ln in lines]
    return [ln for ln in lines if ln]


def _norm_pdf(data: bytes) -> bytes:
    return re.sub(rb"/(CreationDate|ModDate) \(D:[^)]*\)", b"", data)


def check(out: Path, paper: Path) -> int:
    bad = 0
    for name in TABLES:
        ours, theirs = out / "tables" / name, paper / "tables" / name
        if not theirs.exists():
            print(f"MISSING  {theirs}")
            bad += 1
            continue
        a, b = _norm_tex(theirs.read_text()), _norm_tex(ours.read_text())
        if a == b:
            print(f"SAME     tables/{name}")
        else:
            bad += 1
            print(f"DIFFERS  tables/{name}  (- paper, + generated; whitespace removed)")
            for ln in difflib.unified_diff(a, b, lineterm="", n=0):
                if not ln.startswith(("---", "+++", "@@")):
                    print("    " + ln)
    for rel in FIGURES:
        ours, theirs = out / rel, paper / rel
        if not theirs.exists():
            print(f"MISSING  {theirs}")
            bad += 1
        elif _norm_pdf(ours.read_bytes()) == _norm_pdf(theirs.read_bytes()):
            print(f"SAME     {rel}")
        else:
            bad += 1
            print(f"DIFFERS  {rel}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "paper_assets")
    ap.add_argument("--check", type=Path, default=None, metavar="PAPER_DIR",
                    help="compare the generated assets with this paper directory")
    args = ap.parse_args()
    cfg = cfgmod.load(args.config)

    for rel, (rq, src) in FIGURES.items():
        dst = args.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cfg.out_dir(rq, src), dst)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        (args.out / "tables" / name).write_text(build(cfg))
    with open(args.out / "numbers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value", "source"])
        w.writerows(numbers(cfg))
    print(f"wrote {len(FIGURES)} figures, {len(TABLES)} tables and numbers.csv to {args.out}")

    return check(args.out, args.check) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
