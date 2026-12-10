#!/usr/bin/env bash
# ecir_paper/rq2_mechanism/scripts/run_all.sh — runs every RQ2 script the paper needs, one at a
# time and in dependency order. 04 and 06 read raw results/{group}/{config}/recs_*.csv directly
# (common/divergence_io.py); 14 reads rq1_generality/output/training_split/ (run
# rq1_generality/scripts/run_all.sh first); 15 reads 04 and 14; 16 reads 14.
#
# 06 is not used by the paper directly: its user_stability/ output is an input of
# extra_test/r3_statistics/scripts/02_build_h5_per_pair.py.
#
# Each script is idempotent (common/skip.py), so re-running after a partial/failed run is safe and
# cheap: anything already written is skipped.
#
# Usage:
#   ./run_all.sh                                    # config.yaml, full 12-group run
#   ./run_all.sh --config ../../config_test.yaml     # quick 1-group dry run
#   ./run_all.sh --force                             # recompute everything

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SCRIPTS=(
  04_build_h4_rank_persistence.py     # rank hypothesis (rq2_h4), input of 15
  06_build_h6_user_traits.py          # per-user stability (input of extra_test r3 02)
  14_build_list_pass.py               # one pass over all top-10 lists, input of 15 and 16
  15_build_rq2_tests.py               # Table 3
  16_build_position_figure.py         # Fig. 3 and the position numbers in Sec. 5
)

LOG_DIR="../output/.run_all_logs"
mkdir -p "$LOG_DIR"

status=0
for script in "${SCRIPTS[@]}"; do
  log="$LOG_DIR/${script%.py}.log"
  if python3 "$script" "$@" >"$log" 2>&1; then
    echo "OK   $script"
  else
    echo "FAIL $script  (see $log)"
    status=1
    break
  fi
done

exit "$status"
