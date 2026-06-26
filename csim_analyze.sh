#!/bin/bash
# Run the C port of sim_analysis (cross-seed recommendation agreement) natively
# — no container needed.  Builds the binary automatically if missing.
#
# Usage:
#   bash csim_analyze.sh [OPTIONS]
#
# Options:
#   --model       MODEL   restrict to this model (e.g. BPR)
#   --dataset     DATASET restrict to this dataset (e.g. ml-100k)
#   --k           INT     recommendation list depth (default: 10)
#   --threads     N       number of parallel threads (default: nproc)
#   --results-dir DIR     experiment results root (default: results)
#   --out-dir     DIR     output root (default: sim_analysis)

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$PROJ/csim_analysis/build/sim_analysis"

RESULTS_DIR="$PROJ/results"
OUT_DIR="$PROJ/sim_analysis"
MODEL_FILTER=""
DATASET_FILTER=""
K=10
THREADS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)       MODEL_FILTER="$2";   shift 2 ;;
        --dataset)     DATASET_FILTER="$2"; shift 2 ;;
        --k)           K="$2";              shift 2 ;;
        --threads)     THREADS="$2";        shift 2 ;;
        --results-dir) RESULTS_DIR="$2";    shift 2 ;;
        --out-dir)     OUT_DIR="$2";        shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -f "$BIN" ]]; then
    echo "Binary not found — building csim_analysis ..."
    make -C "$PROJ/csim_analysis" all
fi

ARGS=(
    --results-dir "$RESULTS_DIR"
    --out-dir     "$OUT_DIR"
    --k           "$K"
)
[[ -n "$MODEL_FILTER"   ]] && ARGS+=(--model   "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && ARGS+=(--dataset "$DATASET_FILTER")
[[ -n "$THREADS"        ]] && ARGS+=(--threads "$THREADS")

"$BIN" "${ARGS[@]}"

echo ""
echo "Results written to: $OUT_DIR"
