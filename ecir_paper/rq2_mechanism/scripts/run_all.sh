#!/usr/bin/env bash
# ecir_paper/rq2_mechanism/scripts/run_all.sh — runs every RQ2 script. 01-03 read only from
# divergence_analysis/ (already computed for all 12 valid groups; H1-H3 popularity/profile-size
# battery -- see ecir_paper/README.md for why the repo-root script stops at H1-H3, not the full
# H1-H9 battery plan.md originally described (H8/H9 are this project's own extension beyond
# plan.md's original H1-H7, not part of it)). 04-09 (H4-H9) are NOT in divergence_analysis/ at
# all -- they read raw results/{group}/{config}/recs_*.csv, ground_truth.csv, and
# summary_*.jsonl directly (common/divergence_io.py) and compute fresh, entirely within this
# project tree, rather than extending the repo-root script. None of the nine has a real
# ordering dependency on another (07 re-derives its own per-config Jaccard rather than reading
# 06's per-user output -- see 07's own docstring for why 06's pooled-across-configs numbers
# can't be un-pooled for that; 09 is likewise independent of 06/07/H3 despite computing a
# related quantity, see 09's own docstring), so all nine launch in parallel below. Each script
# is itself idempotent (see common/skip.py), so re-running this after a partial/failed run is
# always safe and cheap: anything already written is skipped.
#
# Usage:
#   ./run_all.sh                                    # config.yaml, full 12-group run
#   ./run_all.sh --config ../../config_test.yaml     # quick 1-group dry run
#   ./run_all.sh --force                             # recompute everything

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SCRIPTS=(
  01_build_h1_popularity_persistence.py
  02_build_h2_popularity_breadth.py
  03_build_h3_profile_stability.py
  04_build_h4_rank_persistence.py
  05_build_h5_hit_consistency.py
  06_build_h6_user_traits.py
  07_build_h7_performance_stability.py
  08_build_h8_item_audience_stability.py
  09_build_h9_user_itemset_stability.py
)

EXTRA_ARGS=("$@")
LOG_DIR="../output/.run_all_logs"
mkdir -p "$LOG_DIR"

pids=()
names=()
for script in "${SCRIPTS[@]}"; do
  log="$LOG_DIR/${script%.py}.log"
  python3 "$script" "$@" >"$log" 2>&1 &
  pids+=("$!")
  names+=("$script")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "OK   ${names[$i]}"
  else
    echo "FAIL ${names[$i]}  (see $LOG_DIR/${names[$i]%.py}.log)"
    status=1
  fi
done

# Second stage: 12-16 (the paper's RQ2 figures and tables). 14 reads
# rq1_generality/output/training_split/ (run rq1_generality/scripts/run_all.sh first); 15 and 16
# read 14's outputs, so these run one at a time, in this order, after the first stage.
SEQUENTIAL=(
  12_build_position_curve_compact.py
  13_build_mechanism_table.py
  14_build_list_pass.py
  15_build_rq2_tests.py
  16_build_position_figure.py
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
