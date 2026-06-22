#ifndef STATS_H
#define STATS_H

/* Friedman chi-squared test (repeated-measures, k>=3 treatments, n blocks).
 * block_values[b][k] is the value of treatment k for block b.
 * Returns the statistic and writes the p-value to *p_out. */
double friedman_test(double **block_values, int n_blocks, int k, double *p_out);

/* One-sided Wilcoxon signed-rank test, H1: a > b (paired samples of length n).
 * Matches scipy.stats.wilcoxon(a, b, alternative="greater") in the
 * asymptotic (normal-approximation) regime, zero_method="wilcox" (scipy's
 * default), which is what scipy uses whenever n > 50 -- always true for
 * this project's per-user metric arrays. Returns the W+ statistic and
 * writes the p-value to *p_out. If all paired differences are zero,
 * returns NAN and sets *p_out = 1.0 (matching analyze.py's wrapper). */
double wilcoxon_greater(const double *a, const double *b, int n, double *p_out);

/* Spearman rank correlation and its two-sided p-value (Student-t
 * approximation, matching scipy.stats.spearmanr). */
double spearman_corr(const double *x, const double *y, int n, double *p_out);

#endif
