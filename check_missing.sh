#!/bin/bash
# List configs with missing seeds, i.e. configs whose
# results/{dir_name}/{run_name}/metrics_{run_name}_seed_{N}.csv is absent
# for some seed N in 1..--num-seeds.
#
# Usage:
#   bash check_missing.sh [OPTIONS]
#
# Options:
#   --model       MODEL    only check configs for this model (e.g. BPR)
#   --dataset     DATASET  only check configs for this dataset (e.g. ml-1m)
#   --num-seeds   N        expected model-init seeds per config (default: 5)
#   --config-dir  DIR      root of generated config tree (default: config)
#   --results-dir DIR      root of experiment output (default: results)
#
# Examples:
#   bash check_missing.sh
#   bash check_missing.sh --model BPR --dataset ml-1m
#   bash check_missing.sh --num-seeds 10

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defaults
NUM_SEEDS=5
CONFIG_DIR="$PROJ_DIR/config"
RESULTS_DIR="$PROJ_DIR/results"
MODEL_FILTER=""
DATASET_FILTER=""

# Parse flags
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)        MODEL_FILTER="$2";   shift 2 ;;
        --dataset)      DATASET_FILTER="$2"; shift 2 ;;
        --num-seeds)    NUM_SEEDS="$2";      shift 2 ;;
        --config-dir)   CONFIG_DIR="$2";     shift 2 ;;
        --results-dir)  RESULTS_DIR="$2";    shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -d "$CONFIG_DIR" ]]; then
    echo "Error: config directory not found: $CONFIG_DIR" >&2
    echo "Run: python gen_configs.py" >&2
    exit 1
fi

total=0
complete=0
incomplete=0

for conf_file in "$CONFIG_DIR"/*/*.yaml; do
    [[ -f "$conf_file" ]] || continue

    dir_name="$(basename "$(dirname "$conf_file")")"
    run_name="$(basename "$conf_file" .yaml)"

    # Directory format: {model}_{dsname}_{confname}
    # Dataset names use hyphens not underscores, so the split is unambiguous.
    model="${dir_name%%_*}"
    ds_conf="${dir_name#*_}"
    dataset="${ds_conf%%_*}"

    [[ -n "$MODEL_FILTER"   && "$model"   != "$MODEL_FILTER"   ]] && continue
    [[ -n "$DATASET_FILTER" && "$dataset" != "$DATASET_FILTER" ]] && continue

    total=$((total + 1))
    out_dir="$RESULTS_DIR/$dir_name/$run_name"

    missing=()
    for seed in $(seq 1 "$NUM_SEEDS"); do
        [[ -f "$out_dir/metrics_${run_name}_seed_${seed}.csv" ]] || missing+=("$seed")
    done

    if [[ ${#missing[@]} -eq 0 ]]; then
        complete=$((complete + 1))
    else
        incomplete=$((incomplete + 1))
        joined=$(IFS=,; echo "${missing[*]}")
        echo "[missing seeds: ${joined}] ${model} / ${dataset} / ${run_name}  (${dir_name})"
    fi
done

echo ""
echo "Total configs:     $total"
echo "Complete:           $complete"
echo "Incomplete/missing: $incomplete"
