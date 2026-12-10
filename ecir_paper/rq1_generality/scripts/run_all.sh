#!/usr/bin/env bash
# ecir_paper/rq1_generality/scripts/run_all.sh — runs every RQ1 script the paper needs, one at a
# time and in dependency order (11 -> 12, 13, 17, 22, 23; 13 -> 17; 15 -> 23). 01 and 15 read
# only repo-root inputs (dataset/, results/); 21 reads sim_analysis/. Run this RQ before
# rq2_mechanism and rq3_distribution: rq2's 14 reads 15's training split.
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
  01_build_sparsity_table.py          # Table 1 (dataset statistics)
  11_build_config_seed_means.py       # per-seed val/test NDCG@10 and regret matrices
  12_build_group_anatomy_figure.py    # Fig. 1 (BERT4Rec on ML-1M)
  13_build_multiseed_selection.py     # input of 17
  15_build_training_split.py          # reconstructed train/valid/test split (input of 23, rq2 14)
  17_build_rq1_inference.py           # Table 2 (|C|, regret, permutation tests), ICC
  21_build_list_agreement_overview.py # Fig. 2 (cross-seed list agreement)
  22_build_allseed_selection.py       # multi-seed selection numbers in Sec. 4
  23_build_absolute_table.py          # Table 2 (mean NDCG@10)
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
