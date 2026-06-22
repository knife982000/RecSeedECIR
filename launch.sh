#!/bin/bash
# Submit one Slurm job per config file, optionally filtered by model/dataset.
#
# Usage:
#   bash launch.sh [OPTIONS]
#
# Options:
#   --model     MODEL    only submit jobs for this model (e.g. BPR)
#   --dataset   DATASET  only submit jobs for this dataset (e.g. ml-1m)
#   --num-seeds N        model-init seeds per job (default: 5)
#   --dataset-seed SEED  dataset splitting seed (default: 42)
#   --config-dir  DIR    root of generated config tree (default: config)
#   --results-dir DIR    root for experiment output (default: results)
#   --logs-dir    DIR    Slurm stdout/stderr directory (default: logs)
#
# Examples:
#   bash launch.sh
#   bash launch.sh --model BPR
#   bash launch.sh --dataset ml-1m
#   bash launch.sh --model BPR --dataset ml-1m
#   bash launch.sh --num-seeds 10 --dataset-seed 0

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="$PROJ_DIR/recseed.sif"

# Defaults
NUM_SEEDS=5
DATASET_SEED=42
CONFIG_DIR="$PROJ_DIR/config"
RESULTS_DIR="$PROJ_DIR/results"
LOGS_DIR="$PROJ_DIR/logs"
MODEL_FILTER=""
DATASET_FILTER=""

# Parse flags
while [[ $# -gt 0 ]]; do
    case "$1" in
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

submitted=0
skipped=0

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

    # Skip if the last seed's metrics file already exists; run_seeds.py will
    # handle partial completions within a job automatically.
    if [[ -f "$out_dir/$run_name/metrics_${run_name}_seed_${NUM_SEEDS}.csv" ]]; then
        skipped=$((skipped + 1))
        continue
    fi

    job=$(mktemp /tmp/recseed_XXXXXX.sh)
    cat > "$job" <<SBATCH
#!/bin/bash
#SBATCH --job-name=${model}_${dataset}_${run_name}
#SBATCH --output=${LOGS_DIR}/${dir_name}_${run_name}.out
#SBATCH --error=${LOGS_DIR}/${dir_name}_${run_name}.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=nv-ai-02,nv-ai-03,nv-ai-04

export SINGULARITY_TMPDIR=\$HOME/.singularity/tmp
export SINGULARITY_CACHEDIR=\$HOME/.singularity/cache
mkdir -p "\$SINGULARITY_TMPDIR" "\$SINGULARITY_CACHEDIR"

_logdir=\$(mktemp -d)
_saveddir=\$(mktemp -d)
trap 'rm -rf "\$_logdir" "\$_saveddir"' EXIT

singularity exec --nv --writable-tmpfs \\
    --bind "\$_logdir":/opt/RecBole/log \\
    --bind "\$_saveddir":/opt/RecBole/saved \\
    --bind "${PROJ_DIR}/dataset":/opt/RecBole/dataset \\
    --pwd /opt/RecBole \\
    "${SIF}" python "${PROJ_DIR}/run_seeds.py" \\
        --model ${model} \\
        --dataset ${dataset} \\
        --config "${conf_file}" \\
        --dataset-seed ${DATASET_SEED} \\
        --model-seeds ${model_seeds} \\
        --out-dir "${out_dir}"
SBATCH

    job_id=$(sbatch "$job")
    echo "[${model} / ${dataset} / ${run_name}] $job_id"
    rm "$job"
    submitted=$((submitted + 1))
done

echo ""
echo "Submitted: $submitted"
[[ $skipped -gt 0 ]] && echo "Skipped:   $skipped (last seed already complete)"
