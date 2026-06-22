#!/bin/bash
# Run the C port of analyze_per_group.py (c_analyze/build/analyze_per_group).
#
# The heavy analysis itself is plain C and needs no container. The user
# classification step (user_groups/{dataset}_{confname}.json) does need
# RecBole's dataset loading, so this script checks for missing
# classification files and computes them via analyze_user_groups.py inside
# the Singularity container first (same as analyze_per_group.sh), then runs
# the native C binary for everything else.
#
# Skips any (group, segment) whose analysis-dir already has a
# seed_consistency.csv (matches analyze_per_group.py's own skip-if-exists
# behavior).
#
# Usage:
#   bash canalyze_per_group.sh [OPTIONS]
#
# Options:
#   --model     MODEL        restrict to this model (e.g. BPR)
#   --dataset   DATASET      restrict to this dataset (e.g. ml-100k)
#   --metrics   M [M ...]    metrics to analyse (default: all five)
#   --alpha     FLOAT        significance threshold (default: 0.05)
#   --results-dir DIR        experiment results root (default: results)
#   --analysis-dir DIR       per-group analysis output root (default: analysis_per_group)
#   --user-groups-dir DIR    user classification root (default: user_groups)
#   --dataset-conf-dir DIR   dataset_conf root, used for on-demand classification (default: dataset_conf)
#   --threads   N            worker threads (default: number of CPUs)
#   --skip-classification    never invoke the container; fail instead if a
#                             classification file is missing

set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ/recseed.sif"
BIN="$PROJ/c_analyze/build/analyze_per_group"

RESULTS_DIR="$PROJ/results"
ANALYSIS_DIR="$PROJ/analysis_per_group"
USER_GROUPS_DIR="$PROJ/user_groups"
DATASET_CONF_DIR="$PROJ/dataset_conf"
METRICS="ndcg@10 recall@10 mrr@10 hit@10 precision@10"
ALPHA="0.05"
MODEL_FILTER=""
DATASET_FILTER=""
THREADS=""
SKIP_CLASSIFICATION=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)               MODEL_FILTER="$2";    shift 2 ;;
        --dataset)              DATASET_FILTER="$2"; shift 2 ;;
        --metrics)
            METRICS=""; shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                METRICS="$METRICS $1"; shift
            done
            METRICS="${METRICS# }"
            ;;
        --alpha)                ALPHA="$2";           shift 2 ;;
        --results-dir)          RESULTS_DIR="$2";     shift 2 ;;
        --analysis-dir)         ANALYSIS_DIR="$2";    shift 2 ;;
        --user-groups-dir)      USER_GROUPS_DIR="$2"; shift 2 ;;
        --dataset-conf-dir)     DATASET_CONF_DIR="$2"; shift 2 ;;
        --threads)               THREADS="$2";        shift 2 ;;
        --skip-classification)  SKIP_CLASSIFICATION=1; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -x "$BIN" ]]; then
    echo "Building c_analyze ..."
    make -C "$PROJ/c_analyze" all
fi

# ── Compute any missing user classifications first (needs the container) ───
if [[ $SKIP_CLASSIFICATION -eq 0 ]]; then
    missing=0
    for conf_file in "$DATASET_CONF_DIR"/*.yaml; do
        [[ -f "$conf_file" ]] || continue
        stem="$(basename "$conf_file" .yaml)"
        [[ -f "$USER_GROUPS_DIR/$stem.json" ]] || missing=1
    done

    if [[ $missing -eq 1 ]]; then
        if [[ ! -f "$SIF" ]]; then
            echo "Error: missing user classification(s) and Singularity image not found: $SIF" >&2
            echo "Run analyze_user_groups.py manually, or pass --skip-classification to fail fast instead." >&2
            exit 1
        fi
        echo "Computing missing user classifications via analyze_user_groups.py ..."
        singularity exec --writable-tmpfs \
            --bind "$PROJ":/proj \
            --bind "$PROJ/dataset":/opt/RecBole/dataset \
            --pwd /opt/RecBole \
            "$SIF" python /proj/analyze_user_groups.py \
                --dataset-conf-dir "$DATASET_CONF_DIR" --out-dir "$USER_GROUPS_DIR"
        echo ""
    fi
fi

# ── Run the native C analysis (no container needed) ─────────────────────────
echo "Running c_analyze/build/analyze_per_group ..."

ARGS=(
    --results-dir      "$RESULTS_DIR"
    --analysis-dir      "$ANALYSIS_DIR"
    --user-groups-dir   "$USER_GROUPS_DIR"
    --dataset-conf-dir  "$DATASET_CONF_DIR"
    --metrics           $METRICS
    --alpha             "$ALPHA"
)
[[ -n "$MODEL_FILTER"   ]] && ARGS+=(--model    "$MODEL_FILTER")
[[ -n "$DATASET_FILTER" ]] && ARGS+=(--dataset  "$DATASET_FILTER")
[[ -n "$THREADS"        ]] && ARGS+=(--threads  "$THREADS")

exec "$BIN" "${ARGS[@]}"
