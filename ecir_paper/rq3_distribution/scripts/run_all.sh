#!/usr/bin/env bash
# ecir_paper/rq3_distribution/scripts/run_all.sh — runs every RQ3 script. 01-03 and 05 read
# only from analysis_per_group/ (already computed for all 12 valid groups); 04 and 06 read raw
# per-user results/{group}/{config}/metrics_*.csv directly (see their own docstrings for why; 06
# additionally reads analysis/{group}/cross_regret_*.csv for its already-selected chosen_config
# per seed). 01-06 write to their own subdirectory of rq3_distribution/output/, never to another
# script's output, so they are launched together and simply waited on. 07 is the one exception:
# it reads 06's own segment_crossregret.csv output, so it runs in a second, sequential batch
# after the first batch (including 06) has fully finished -- launching it in the same parallel
# batch would race 06's write. Each script is itself idempotent (see common/skip.py), so
# re-running this after a partial/failed run is always safe and cheap: anything already written
# is skipped.
#
# Usage:
#   ./run_all.sh                                    # config.yaml, full 12-group run
#   ./run_all.sh --config ../../config_test.yaml     # quick 1-group dry run
#   ./run_all.sh --force                             # recompute everything

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SCRIPTS=(
  01_build_segment_regret_figure.py
  02_build_segment_summary_table.py
  03_build_segment_significance_grid.py
  04_build_segment_best_config_table.py
  05_build_segment_regret_abs_figure.py
  06_build_segment_crossregret_test.py
)
SCRIPTS_AFTER=(
  07_build_segment_crossregret_figure.py
)

LOG_DIR="../output/.run_all_logs"
mkdir -p "$LOG_DIR"

status=0
run_batch() {
  local pids=() names=()
  for script in "$@"; do
    local log="$LOG_DIR/${script%.py}.log"
    python3 "$script" "${EXTRA_ARGS[@]}" >"$log" 2>&1 &
    pids+=("$!")
    names+=("$script")
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "OK   ${names[$i]}"
    else
      echo "FAIL ${names[$i]}  (see $LOG_DIR/${names[$i]%.py}.log)"
      status=1
    fi
  done
}

EXTRA_ARGS=("$@")
run_batch "${SCRIPTS[@]}"
run_batch "${SCRIPTS_AFTER[@]}"

exit "$status"
