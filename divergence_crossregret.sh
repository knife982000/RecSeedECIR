#!/bin/bash
# Run divergence_analysis.py (H1-H7 cross-seed divergence-mechanism battery)
# and crossregret_test.py (same-seed vs. cross-seed val->test regret test)
# inside the Singularity container.
#
# Usage:
#   bash divergence_crossregret.sh [OPTIONS]
#
# Options:
#   --model         MODEL      restrict to this model (divergence_analysis.py only)
#   --dataset       DATASET    restrict to this dataset (divergence_analysis.py only)
#   --models        M [M ...]  restrict to these models (crossregret_test.py only; default: BPR NeuMF BERT4Rec SASRec)
#   --datasets      D [D ...]  restrict to these datasets (crossregret_test.py only; default: ml-1m Amazon-All-Beauty steam-merged)
#   --k             INT        recommendation list depth for divergence_analysis.py (default: 10)
#   --alpha         FLOAT      significance threshold (default: 0.05)
#   --parallel      INT        crossregret_test.py: groups to process concurrently, each in its own process (default: 1; 0 = nproc)
#   --skip-existing            divergence_analysis.py: skip groups whose user_stability.csv already exists
#   --results-dir   DIR        experiment results root (default: results) --
#                               input to both divergence_analysis.py and
#                               crossregret_test.py (the latter no longer
#                               reads analyze.py's analysis/ output)
#   --dataset-dir   DIR        raw dataset root (default: dataset)
#   --divergence-out-dir  DIR  divergence_analysis.py output root (default: divergence_analysis)
#   --crossregret-out-dir DIR  crossregret_test.py output root (default: crossregret_test)
#   --only-divergence          skip crossregret_test.py
#   --only-crossregret         skip divergence_analysis.py

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ/recseed.sif"

RESULTS_DIR="$PROJ/results"
DATASET_DIR="$PROJ/dataset"
DIVERGENCE_OUT_DIR="$PROJ/divergence_analysis"
CROSSREGRET_OUT_DIR="$PROJ/crossregret_test"
MODEL_FILTER=""
DATASET_FILTER=""
CR_MODELS=()
CR_DATASETS=()
K=10
N_PERM=1000
ALPHA="0.05"
PARALLEL=1
SKIP_EXISTING=0
RUN_DIVERGENCE=1
RUN_CROSSREGRET=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)               MODEL_FILTER="$2";   shift 2 ;;
        --dataset)             DATASET_FILTER="$2"; shift 2 ;;
        --models)
            CR_MODELS=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                CR_MODELS+=("$1"); shift
            done
            ;;
        --datasets)
            CR_DATASETS=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                CR_DATASETS+=("$1"); shift
            done
            ;;
        --k)                   K="$2";              shift 2 ;;
        --n-perm)              N_PERM="$2";         shift 2 ;;
        --alpha)               ALPHA="$2";          shift 2 ;;
        --parallel)            PARALLEL="$2";       shift 2 ;;
        --skip-existing)       SKIP_EXISTING=1;     shift ;;
        --results-dir)         RESULTS_DIR="$2";    shift 2 ;;
        --dataset-dir)         DATASET_DIR="$2";    shift 2 ;;
        --divergence-out-dir)  DIVERGENCE_OUT_DIR="$2";  shift 2 ;;
        --crossregret-out-dir) CROSSREGRET_OUT_DIR="$2"; shift 2 ;;
        --only-divergence)     RUN_CROSSREGRET=0;   shift ;;
        --only-crossregret)    RUN_DIVERGENCE=0;    shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -f "$SIF" ]]; then
    echo "Error: Singularity image not found: $SIF" >&2
    exit 1
fi

_sif_run() {
    # Bind at the SAME absolute path (not remapped to /proj)
    singularity exec --writable-tmpfs \
        --bind "$PROJ":"$PROJ" --pwd "$PROJ" \
        "$SIF" "$@"
}

if [[ $RUN_DIVERGENCE -eq 1 ]]; then
    echo "Running divergence_analysis.py ..."
    DIV_ARGS=(
        --results-dir     "$RESULTS_DIR"
        --out-dir         "$DIVERGENCE_OUT_DIR"
        --dataset-dir     "$DATASET_DIR"
        --k               "$K"
        --parallel        "$PARALLEL"
        --alpha           "$ALPHA"
    )
    [[ -n "$MODEL_FILTER"   ]] && DIV_ARGS+=(--model   "$MODEL_FILTER")
    [[ -n "$DATASET_FILTER" ]] && DIV_ARGS+=(--dataset "$DATASET_FILTER")
    [[ $SKIP_EXISTING -eq 1 ]] && DIV_ARGS+=(--skip-existing)
    _sif_run python "$PROJ/divergence_analysis.py" "${DIV_ARGS[@]}"
    echo ""
fi

if [[ $RUN_CROSSREGRET -eq 1 ]]; then
    echo "Running crossregret_test.py ..."
    CR_ARGS=(
        --results-dir  "$RESULTS_DIR"
        --out-dir      "$CROSSREGRET_OUT_DIR"
        --alpha        "$ALPHA"
        --parallel     "$PARALLEL"
    )
    [[ ${#CR_MODELS[@]}   -gt 0 ]] && CR_ARGS+=(--models   "${CR_MODELS[@]}")
    [[ ${#CR_DATASETS[@]} -gt 0 ]] && CR_ARGS+=(--datasets "${CR_DATASETS[@]}")
    _sif_run python "$PROJ/crossregret_test.py" "${CR_ARGS[@]}"
    echo ""
fi

echo "Done."
[[ $RUN_DIVERGENCE  -eq 1 ]] && echo "Divergence analysis : $DIVERGENCE_OUT_DIR"
[[ $RUN_CROSSREGRET -eq 1 ]] && echo "Cross-regret test    : $CROSSREGRET_OUT_DIR"
