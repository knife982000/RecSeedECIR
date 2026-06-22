#include <stdlib.h>
#include <math.h>
#include "stats.h"
#include "specialfunc.h"

typedef struct { double val; int idx; } VI;

static int cmp_vi(const void *a, const void *b) {
    double da = ((const VI *)a)->val, db = ((const VI *)b)->val;
    return (da > db) - (da < db);
}

/* Average ("fractional") ranking of vals[0..n), ties get the mean of the
 * ranks they would occupy. Returns sum(t^3 - t) over tie groups (the
 * standard tie-correction term; matches scipy's `_rankdata(..., 'average',
 * return_ties=True)` up to the order in which group sizes are reported,
 * which does not affect this sum). */
static double rank_average(const double *vals, int n, double *ranks_out) {
    VI *arr = malloc((size_t)n * sizeof(VI));
    for (int i = 0; i < n; i++) { arr[i].val = vals[i]; arr[i].idx = i; }
    qsort(arr, (size_t)n, sizeof(VI), cmp_vi);

    double tie_correction = 0.0;
    int i = 0;
    while (i < n) {
        int j = i;
        while (j + 1 < n && arr[j + 1].val == arr[i].val) j++;
        double avg_rank = ((i + 1) + (j + 1)) / 2.0;  /* 1-based ranks */
        double t = (double)(j - i + 1);
        tie_correction += t * t * t - t;
        for (int m = i; m <= j; m++) ranks_out[arr[m].idx] = avg_rank;
        i = j + 1;
    }
    free(arr);
    return tie_correction;
}

double friedman_test(double **block_values, int n_blocks, int k, double *p_out) {
    double *Rj = calloc((size_t)k, sizeof(double));
    double *ranks = malloc((size_t)k * sizeof(double));
    double ties_sum = 0.0;

    for (int b = 0; b < n_blocks; b++) {
        ties_sum += rank_average(block_values[b], k, ranks);
        for (int j = 0; j < k; j++) Rj[j] += ranks[j];
    }

    double ssbn = 0.0;
    for (int j = 0; j < k; j++) ssbn += Rj[j] * Rj[j];

    double n = (double)n_blocks;
    double c = 1.0 - ties_sum / (k * (k * (double)k - 1.0) * n);
    double statistic = (12.0 / (k * n * (k + 1.0)) * ssbn - 3.0 * n * (k + 1.0)) / c;
    double df = (double)(k - 1);
    *p_out = chi2_sf(statistic, df);

    free(Rj);
    free(ranks);
    return statistic;
}

double wilcoxon_greater(const double *a, const double *b, int n, double *p_out) {
    int all_zero = 1;
    for (int i = 0; i < n; i++) {
        if (a[i] - b[i] != 0.0) { all_zero = 0; break; }
    }
    if (all_zero) { *p_out = 1.0; return NAN; }

    double *absd = malloc((size_t)n * sizeof(double));
    double *sign = malloc((size_t)n * sizeof(double));
    int m = 0;
    for (int i = 0; i < n; i++) {
        double diff = a[i] - b[i];
        if (diff == 0.0) continue;  /* zero_method="wilcox": drop zero diffs */
        absd[m] = fabs(diff);
        sign[m] = (diff > 0.0) ? 1.0 : -1.0;
        m++;
    }

    double *ranks = malloc((size_t)m * sizeof(double));
    double tie_corr = rank_average(absd, m, ranks);

    double r_plus = 0.0;
    for (int i = 0; i < m; i++) {
        if (sign[i] > 0.0) r_plus += ranks[i];
    }

    double mn = m * (m + 1.0) / 4.0;
    double se2 = m * (m + 1.0) * (2.0 * m + 1.0);
    double var = (se2 - tie_corr / 2.0) / 24.0;
    double se = sqrt(var);
    double z = (r_plus - mn) / se;
    /* analyze.py calls wilcoxon(a, b, alternative="greater") without
     * overriding `correction`, whose default is False -- no continuity
     * correction is applied. */
    *p_out = norm_sf(z);

    free(absd);
    free(sign);
    free(ranks);
    return r_plus;
}

double spearman_corr(const double *x, const double *y, int n, double *p_out) {
    double *rx = malloc((size_t)n * sizeof(double));
    double *ry = malloc((size_t)n * sizeof(double));
    rank_average(x, n, rx);
    rank_average(y, n, ry);

    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
    mx /= n; my /= n;

    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = rx[i] - mx, dy = ry[i] - my;
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    double rs = sxy / sqrt(sxx * syy);

    double dof = (double)(n - 2);
    double radicand = dof / ((rs + 1.0) * (1.0 - rs));
    if (radicand < 0.0) radicand = 0.0;
    double t = rs * sqrt(radicand);
    double p = 2.0 * t_sf(fabs(t), dof);
    if (p > 1.0) p = 1.0;
    *p_out = p;

    free(rx);
    free(ry);
    return rs;
}
