#!/usr/bin/env bash
# ecir_paper/rq1_generality/scripts/run_all.sh — runs every RQ1 script (plan.md §5.1's asset
# audit, items 1/2/3a/3b/3c/4). All seven are mutually independent -- each reads only from
# repo-root precomputed sources (results/, analysis/, sim_analysis/, cross_test/, dataset/)
# and writes to its own subdirectory of rq1_generality/output/, never to another script's
# output -- so they are launched together and simply waited on. Each script is itself
# idempotent (see common/skip.py) and internally parallel where its own work is parallelizable
# (see common/parallel.py), so re-running this after a partial/failed run is always safe and
# cheap: anything already written is skipped.
#
# Usage:
#   ./run_all.sh                                    # config.yaml, full 12-group run
#   ./run_all.sh --config ../../config_test.yaml     # quick 1-group dry run
#   ./run_all.sh --force                             # recompute everything
#
# 02_build_popularity_curve.py and 07_build_profile_length_curve.py never take --config (see
# their own docstrings — they always use config.yaml); any --config passed here is not
# forwarded to them, --force still is.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SCRIPTS=(
  01_build_sparsity_table.py
  02_build_popularity_curve.py
  03_build_figure_grid.py
  04_build_regret_tables.py
  05_build_breadth_heatmap.py
  06_copy_cross_test_summary.py
  07_build_profile_length_curve.py
  08_build_val_test_seed_figure.py
  09_build_best_config_stability.py
)

FORCE_ONLY=()
for a in "$@"; do
  [[ "$a" == "--force" ]] && FORCE_ONLY=(--force)
done

EXTRA_ARGS=("$@")
LOG_DIR="../output/.run_all_logs"
mkdir -p "$LOG_DIR"

pids=()
names=()
for script in "${SCRIPTS[@]}"; do
  log="$LOG_DIR/${script%.py}.log"
  if [[ "$script" == "02_build_popularity_curve.py" || "$script" == "07_build_profile_length_curve.py" ]]; then
    python3 "$script" "${FORCE_ONLY[@]}" >"$log" 2>&1 &
  else
    python3 "$script" "$@" >"$log" 2>&1 &
  fi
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

# Second stage: 11-21 (per-seed means and regret matrices, the paper's RQ1 figures and tables,
# and the robustness analyses). They read each other's outputs
# (11 -> 12, 13, 17, 18, 19, 23, 24; 13 -> 14, 17, 19; 15 -> 16, 23, 24; 17 -> 20), so they run one at a time, in
# this order, after the first stage. 12 is run with --all, so the per-group anatomy figure is
# built for all 12 (model, dataset) groups. Run this RQ before rq2_mechanism and rq3_distribution:
# rq2's 14 and rq3's 13 read 15's training split, rq3's 14 reads 11's regret matrix.
SEQUENTIAL=(
  11_build_config_seed_means.py
  12_build_group_anatomy_figure.py
  13_build_multiseed_selection.py
  14_build_selection_summary_figure.py
  15_build_training_split.py
  16_build_dataset_table.py
  17_build_rq1_inference.py
  18_build_hardware_check.py
  19_build_matched_population.py
  20_build_rq1_summary_figure.py
  21_build_list_agreement_overview.py
  22_build_allseed_selection.py
  23_build_absolute_table.py
  24_build_degeneracy.py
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
