#!/bin/bash
# Run the C port of analyze.py (c_analyze/build/analyze). No Singularity
# container needed -- the C analysis has no Python/RecBole dependency, it
# only reads the per-seed CSVs already produced by run_seeds.py.
#
# Skips any group whose analysis-dir already has a seed_consistency.csv
# (matches analyze.py's own skip-if-exists behavior).
#
# Usage:
#   bash canalyze.sh [OPTIONS]
#
# Options:
#   --model     MODEL        restrict to this model (e.g. BPR)
#   --dataset   DATASET      restrict to this dataset (e.g. ml-100k)
#   --metrics   M [M ...]    metrics to analyse (default: all five)
#   --alpha     FLOAT        significance threshold (default: 0.05)
#   --results-dir DIR        experiment results root (default: results)
#   --analysis-dir DIR       analysis output root (default: analysis)
#   --threads   N            worker threads (default: number of CPUs)

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$PROJ/c_analyze/build/analyze"

RESULTS_DIR="$PROJ/results"
ANALYSIS_DIR="$PROJ/analysis"
METRICS="ndcg@10 recall@10 mrr@10 hit@10 precision@10"
ALPHA="0.05"
MODEL_FILTER=""
DATASET_FILTER=""
THREADS=""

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
        --threads)      THREADS="$2";        shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -x "$BIN" ]]; then
    echo "Building c_analyze ..."
    make -C "$PROJ/c_analyze" all
fi

ARGS=(
    --results-dir  "$RESULTS_DIR"
    --analysis-dir "$ANALYSIS_DIR"
    --metrics      $METRICS
    --alpha        "$ALPHA"
)
[[ -n "$MODEL_FILTER"   ]] && ARGS+=(--model    "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && ARGS+=(--dataset  "$DATASET_FILTER")
[[ -n "$THREADS"        ]] && ARGS+=(--threads  "$THREADS")

exec "$BIN" "${ARGS[@]}"
