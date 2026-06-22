#!/bin/bash
# Run the full analysis pipeline (analyze.py + plot.py) inside the Singularity container.
#
# Usage:
#   bash analyze.sh [OPTIONS]
#
# Options:
#   --model     MODEL        restrict to this model (e.g. BPR)
#   --dataset   DATASET      restrict to this dataset (e.g. ml-100k)
#   --metrics   M [M ...]    metrics to analyse (default: all five)
#   --alpha     FLOAT        significance threshold (default: 0.05)
#   --results-dir DIR        experiment results root (default: results)
#   --analysis-dir DIR       analysis output root (default: analysis)
#   --figures-dir DIR        figure output root (default: figures)
#   --no-figures             skip figure generation

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ/recseed.sif"
LIB="$PROJ/lib"          # local pip target for plotting deps

RESULTS_DIR="$PROJ/results"
ANALYSIS_DIR="$PROJ/analysis"
FIGURES_DIR="$PROJ/figures"
METRICS="ndcg@10 recall@10 mrr@10 hit@10 precision@10"
ALPHA="0.05"
MODEL_FILTER=""
DATASET_FILTER=""
SKIP_FIGURES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL_FILTER="$2";   shift 2 ;;
        --dataset)      DATASET_FILTER="$2"; shift 2 ;;
        --metrics)
            METRICS=""; shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                METRICS="$METRICS $1"; shift
            done
            METRICS="${METRICS# }"
            ;;
        --alpha)        ALPHA="$2";          shift 2 ;;
        --results-dir)  RESULTS_DIR="$2";    shift 2 ;;
        --analysis-dir) ANALYSIS_DIR="$2";   shift 2 ;;
        --figures-dir)  FIGURES_DIR="$2";    shift 2 ;;
        --no-figures)   SKIP_FIGURES=1;      shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -f "$SIF" ]]; then
    echo "Error: Singularity image not found: $SIF" >&2
    exit 1
fi

_bind="$PROJ":/proj
_sif_run() {
    singularity exec --writable-tmpfs \
        --bind "$_bind" --pwd /proj \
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

# ── Run analysis ─────────────────────────────────────────────────────────────
echo ""
echo "Running analyze.py ..."

ANALYZE_ARGS=(
    --results-dir  "$RESULTS_DIR"
    --analysis-dir "$ANALYSIS_DIR"
    --metrics      $METRICS
    --alpha        "$ALPHA"
)
[[ -n "$MODEL_FILTER"   ]] && ANALYZE_ARGS+=(--model   "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && ANALYZE_ARGS+=(--dataset "$DATASET_FILTER")

_sif_run python /proj/analyze.py "${ANALYZE_ARGS[@]}"

# ── Run figure generation ─────────────────────────────────────────────────────
if [[ $SKIP_FIGURES -eq 1 ]]; then
    echo "Skipping figure generation (--no-figures)."
    exit 0
fi

echo ""
echo "Running plot.py ..."

PLOT_ARGS=(
    --results-dir  "$RESULTS_DIR"
    --analysis-dir "$ANALYSIS_DIR"
    --figures-dir  "$FIGURES_DIR"
    --metrics      $METRICS
    --alpha        "$ALPHA"
)
[[ -n "$MODEL_FILTER"   ]] && PLOT_ARGS+=(--model   "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && PLOT_ARGS+=(--dataset "$DATASET_FILTER")

singularity exec --writable-tmpfs \
    --bind "$_bind" --pwd /proj \
    --env PYTHONPATH=/proj/lib \
    "$SIF" python /proj/plot.py "${PLOT_ARGS[@]}"

echo ""
echo "All done."
