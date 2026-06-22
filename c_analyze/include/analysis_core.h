#ifndef ANALYSIS_CORE_H
#define ANALYSIS_CORE_H

#include "groupdata.h"

/* Runs the full analyze.py-equivalent suite (seed consistency, comparison
 * matrices, val->test generalisation, rank correlation, regret, cross-seed
 * regret, top-k overlap, pairwise comparison) on `g` and writes CSVs to
 * `out_dir`. Used directly by analyze.c (whole population) and by
 * analyze_per_group.c (on a per-user-segment-filtered GroupData). */
void analyze_full_group(GroupData *g, char **metrics, int n_metrics,
                         double alpha, int n_threads, const char *out_dir);

#endif
