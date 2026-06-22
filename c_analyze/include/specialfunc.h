#ifndef SPECIALFUNC_H
#define SPECIALFUNC_H

/* numpy's pairwise (cascade) summation algorithm (PW_BLOCKSIZE=128, unroll
 * factor 8; see numpy's loops_utils.h). Order-dependent: callers that need
 * to match a pandas/numpy .mean() bit-for-bit must sum in the same order
 * pandas would (typically file/array order, not necessarily sorted). */
double pairwise_sum(const double *a, long n);

/* pairwise_sum(a,n)/n. */
double npy_mean(const double *a, long n);

/* pandas' groupby-aggregation compensated (Kahan-style) summation, as used
 * by `groupby(...).mean()` (pandas/_libs/groupby.pyx group_mean) -- this is
 * a *different* algorithm from numpy's pairwise_sum used by plain
 * Series.mean(), and the two can disagree at the ULP level. */
double pandas_groupby_sum(const double *a, int n);
double pandas_groupby_mean(const double *a, int n);

/* Standard normal survival function: P(Z > z). */
double norm_sf(double z);

/* Chi-squared survival function: P(X > x) for df degrees of freedom. */
double chi2_sf(double x, double df);

/* Student-t survival function: P(T > t) for df degrees of freedom. */
double t_sf(double t, double df);

#endif
