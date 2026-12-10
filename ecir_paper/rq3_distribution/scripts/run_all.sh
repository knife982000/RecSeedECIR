#!/usr/bin/env bash
# ecir_paper/rq3_distribution/scripts/run_all.sh — runs every RQ3 script the paper needs, one at
# a time and in dependency order. 06 and 09 read raw per-user results/{group}/{config}/
# metrics_*.csv / recs_*.csv, user_groups/ and analysis/{group}/cross_regret_*.csv; 07 reads 06's
# segment_crossregret.csv and 10 reads 09's h2_jaccard_paired.csv / h3_ao_paired.csv.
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
  06_build_segment_crossregret_test.py   # Table 4
  07_build_segment_crossregret_figure.py # Fig. 4a
  09_build_segment_trend_tests.py        # Table 5
  10_build_segment_trend_figure.py       # Fig. 4b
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
