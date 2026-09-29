#!/usr/bin/env bash
# ecir_paper/rq3_distribution/scripts/run_all.sh — runs every RQ3 script. 01-03 and 05 read
# only from analysis_per_group/ (already computed for all 12 valid groups); 04, 06, and 09 read
# raw per-user results/{group}/{config}/metrics_*.csv or recs_*.csv directly (see their own
# docstrings for why; 06 and 09 additionally read analysis/{group}/cross_regret_*.csv for the
# already-selected chosen_config per seed). 01-06 and 09 write to their own subdirectory of
# rq3_distribution/output/, never to another script's output, so they are launched together and
# simply waited on. 07 and 10 are the exceptions: 07 reads 06's own segment_crossregret.csv
# output, and 10 reads 09's own h2_jaccard_paired.csv/h3_ao_paired.csv output, so both run in a
# second, sequential batch after the first batch (including 06 and 09) has fully finished --
# launching either in the same parallel batch would race its own source script's write. Each
# script is itself idempotent (see common/skip.py), so re-running this after a partial/failed
# run is always safe and cheap: anything already written is skipped.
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
  09_build_segment_trend_tests.py
)
SCRIPTS_AFTER=(
  07_build_segment_crossregret_figure.py
  10_build_segment_trend_figure.py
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

# Third stage: 11-16 (the paper's RQ3 figures and tables on training-profile groups). 13 reads
# rq1_generality/output/training_split/, 14 reads rq1_generality/output/seed_means/, 15 reads
# rq2_mechanism/output/list_pass/ (run the rq1 and rq2 run_all.sh first); 14-16 read 13's groups,
# so these run one at a time, in this order, after the first two stages.
SEQUENTIAL=(
  11_build_segment_figure_compact.py
  12_build_segment_crossregret_table.py
  13_build_training_profile_groups.py
  14_build_group_regret.py
  15_build_group_stability.py
  16_build_group_outputs.py
)
if [[ "$status" -eq 0 ]]; then
  for script in "${SEQUENTIAL[@]}"; do
    log="$LOG_DIR/${script%.py}.log"
    extra=()
    [[ "$script" == 12_build_group_anatomy_figure.py ]] && extra=(--all)
    if python3 "$script" "${extra[@]}" "${EXTRA_ARGS[@]}" >"$log" 2>&1; then
      echo "OK   $script"
    else
      echo "FAIL $script  (see $log)"
      status=1
      break
    fi
  done
fi

exit "$status"
