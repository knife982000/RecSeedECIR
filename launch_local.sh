#!/bin/bash
# Run experiments directly on the local machine (no Slurm), N at a time.
#
# Usage:
#   bash launch_local.sh [OPTIONS]
#
# Options:
#   --parallel    N        experiments to run concurrently (default: 1)
#   --model       MODEL    only run configs for this model (e.g. BPR)
#   --dataset     DATASET  only run configs for this dataset (e.g. ml-1m)
#   --num-seeds   N        model-init seeds per config (default: 5)
#   --dataset-seed SEED    dataset splitting seed (default: 42)
#   --config-dir  DIR      root of generated config tree (default: config)
#   --results-dir DIR      root for experiment output (default: results)
#   --logs-dir    DIR      stdout/stderr directory (default: logs)
#
# Examples:
#   bash launch_local.sh
#   bash launch_local.sh --parallel 3
#   bash launch_local.sh --parallel 2 --model BPR --dataset ml-1m

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ_DIR/recseed.sif"

# Defaults
PARALLEL=1
NUM_SEEDS=10
DATASET_SEED=42
CONFIG_DIR="$PROJ_DIR/config"
RESULTS_DIR="$PROJ_DIR/results"
LOGS_DIR="$PROJ_DIR/logs"
MODEL_FILTER=""
DATASET_FILTER=""

# Parse flags
while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel)     PARALLEL="$2";       shift 2 ;;
        --model)        MODEL_FILTER="$2";   shift 2 ;;
        --dataset)      DATASET_FILTER="$2"; shift 2 ;;
        --num-seeds)    NUM_SEEDS="$2";      shift 2 ;;
        --dataset-seed) DATASET_SEED="$2";   shift 2 ;;
        --config-dir)   CONFIG_DIR="$2";     shift 2 ;;
        --results-dir)  RESULTS_DIR="$2";    shift 2 ;;
        --logs-dir)     LOGS_DIR="$2";       shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -f "$SIF" ]]; then
    echo "Error: Singularity image not found: $SIF" >&2
    exit 1
fi

if [[ ! -d "$CONFIG_DIR" ]]; then
    echo "Error: config directory not found: $CONFIG_DIR" >&2
    echo "Run: python gen_configs.py" >&2
    exit 1
fi

mkdir -p "$LOGS_DIR" "$RESULTS_DIR"

# Build the --model-seeds argument: "1 2 3 ... NUM_SEEDS"
model_seeds=$(seq 1 "$NUM_SEEDS" | tr '\n' ' ' | sed 's/ $//')

run_config() {
    local conf_file="$1" model="$2" dataset="$3" run_name="$4" out_dir="$5" dir_name="$6"

    local _logdir _saveddir
    _logdir=$(mktemp -d)
    _saveddir=$(mktemp -d)

    apptainer exec --nv --writable-tmpfs \
        --bind "$_logdir":/opt/RecBole/log \
        --bind "$_saveddir":/opt/RecBole/saved \
        --bind "$PROJ_DIR/dataset":/opt/RecBole/dataset \
        --pwd /opt/RecBole \
        "$SIF" python "$PROJ_DIR/run_seeds.py" \
            --model "$model" \
            --dataset "$dataset" \
            --config "$conf_file" \
            --dataset-seed "$DATASET_SEED" \
            --model-seeds $model_seeds \
            --out-dir "$out_dir" \
        > "$LOGS_DIR/${dir_name}_${run_name}.out" 2> "$LOGS_DIR/${dir_name}_${run_name}.err"
    local status=$?

    rm -rf "$_logdir" "$_saveddir"
    return $status
}

run=0
skipped=0
declare -a PIDS=()
declare -a PID_LABELS=()
running=0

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

    out_dir="$RESULTS_DIR/$dir_name"

    if [[ -f "$out_dir/$run_name/metrics_${run_name}_seed_${NUM_SEEDS}.csv" ]]; then
        skipped=$((skipped + 1))
        continue
    fi

    label="${model} / ${dataset} / ${run_name}"
    echo "[start] $label"
    run_config "$conf_file" "$model" "$dataset" "$run_name" "$out_dir" "$dir_name" &
    PIDS+=("$!")
    PID_LABELS+=("$label")
    running=$((running + 1))
    run=$((run + 1))

    if (( running >= PARALLEL )); then
        wait "${PIDS[0]}" || echo "[failed] ${PID_LABELS[0]}" >&2
        echo "[done]  ${PID_LABELS[0]}"
        PIDS=("${PIDS[@]:1}")
        PID_LABELS=("${PID_LABELS[@]:1}")
        running=$((running - 1))
    fi
done

for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" || echo "[failed] ${PID_LABELS[$i]}" >&2
    echo "[done]  ${PID_LABELS[$i]}"
done

echo ""
echo "Ran:     $run"
[[ $skipped -gt 0 ]] && echo "Skipped: $skipped (last seed already complete)"
