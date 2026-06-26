#!/bin/bash
# Run sim_analysis.py + sim_plot.py (cross-seed recommendation agreement)
# inside the Singularity container.
#
# Usage:
#   bash sim_analyze.sh [OPTIONS]
#
# Options:
#   --model       MODEL   restrict to this model (e.g. BPR)
#   --dataset     DATASET restrict to this dataset (e.g. ml-100k)
#   --k           INT     recommendation list depth (default: 10)
#   --results-dir DIR     experiment results root (default: results)
#   --out-dir     DIR     analysis output root (default: sim_analysis)
#   --figures-dir DIR     figures output root (default: figures_sim)
#   --no-figures          skip figure generation

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ/recseed.sif"
LIB="$PROJ/lib"

RESULTS_DIR="$PROJ/results"
OUT_DIR="$PROJ/sim_analysis"
FIGURES_DIR="$PROJ/figures_sim"
MODEL_FILTER=""
DATASET_FILTER=""
K=10
SKIP_FIGURES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL_FILTER="$2";   shift 2 ;;
        --dataset)      DATASET_FILTER="$2"; shift 2 ;;
        --k)            K="$2";              shift 2 ;;
        --results-dir)  RESULTS_DIR="$2";    shift 2 ;;
        --out-dir)      OUT_DIR="$2";        shift 2 ;;
        --figures-dir)  FIGURES_DIR="$2";    shift 2 ;;
        --no-figures)   SKIP_FIGURES=1;      shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -f "$SIF" ]]; then
    echo "Error: Singularity image not found: $SIF" >&2
    exit 1
fi

_sif_run() {
    singularity exec --writable-tmpfs \
        --bind "$PROJ":/proj --pwd /proj \
        "$SIF" "$@"
}

# ── Install plotting dependencies into lib/ (once) ──────────────────────────
if [[ $SKIP_FIGURES -eq 0 ]]; then
    if [[ ! -d "$LIB/matplotlib" ]]; then
        echo "Installing plotting dependencies to $LIB/ ..."
        mkdir -p "$LIB"
        _sif_run pip install --quiet --target /proj/lib matplotlib seaborn
        echo "Done."
    fi
fi

# ── Analysis ─────────────────────────────────────────────────────────────────
ANALYSIS_ARGS=(
    --results-dir "$RESULTS_DIR"
    --out-dir     "$OUT_DIR"
    --k           "$K"
)
[[ -n "$MODEL_FILTER"   ]] && ANALYSIS_ARGS+=(--model   "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && ANALYSIS_ARGS+=(--dataset "$DATASET_FILTER")

echo "Running sim_analysis.py ..."
_sif_run python /proj/sim_analysis.py "${ANALYSIS_ARGS[@]}"

# ── Figures ───────────────────────────────────────────────────────────────────
if [[ $SKIP_FIGURES -eq 0 ]]; then
    PLOT_ARGS=(
        --sim-dir     "$OUT_DIR"
        --results-dir "$RESULTS_DIR"
        --figures-dir "$FIGURES_DIR"
    )
    [[ -n "$MODEL_FILTER"   ]] && PLOT_ARGS+=(--model   "$MODEL_FILTER")
    [[ -n "$DATASET_FILTER" ]] && PLOT_ARGS+=(--dataset "$DATASET_FILTER")

    echo ""
    echo "Running sim_plot.py ..."
    singularity exec --writable-tmpfs \
        --bind "$PROJ":/proj --pwd /proj \
        --env PYTHONPATH=/proj/lib \
        "$SIF" python /proj/sim_plot.py "${PLOT_ARGS[@]}"
fi

echo ""
echo "Analysis : $OUT_DIR"
[[ $SKIP_FIGURES -eq 0 ]] && echo "Figures  : $FIGURES_DIR"
