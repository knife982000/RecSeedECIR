/* Special functions needed for the hypothesis tests used by analyze.py:
 * the normal, chi-squared and Student-t survival functions. Implemented
 * via the regularized incomplete gamma and beta functions, using the
 * standard series / continued-fraction (Lentz's method) algorithms. */

#include <math.h>
#include "specialfunc.h"

#define ITMAX 500
#define EPS 3.0e-16
#define FPMIN 1.0e-300

/* Lower regularized incomplete gamma P(a,x) via its series expansion.
 * Valid (well-conditioned) for x < a+1. */
static double gammap_series(double a, double x) {
    if (x <= 0.0) return 0.0;
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= ITMAX; n++) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (fabs(del) < fabs(sum) * EPS) break;
    }
    return sum * exp(-x + a * log(x) - lgamma(a));
}

/* Upper regularized incomplete gamma Q(a,x) via its continued fraction.
 * Valid (well-conditioned) for x >= a+1. */
static double gammaq_cf(double a, double x) {
    double b = x + 1.0 - a;
    double c = 1.0 / FPMIN;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= ITMAX; i++) {
        double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = b + an / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < EPS) break;
    }
    return exp(-x + a * log(x) - lgamma(a)) * h;
}

/* Regularized upper incomplete gamma Q(a,x) = 1 - P(a,x). */
static double gammaq(double a, double x) {
    if (x < 0.0 || a <= 0.0) return 1.0;
    if (x == 0.0) return 1.0;
    if (x < a + 1.0) {
        return 1.0 - gammap_series(a, x);
    }
    return gammaq_cf(a, x);
}

/* Continued fraction (Lentz's method) used by the regularized incomplete
 * beta function. */
static double betacf(double a, double b, double x) {
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= ITMAX; m++) {
        double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < EPS) break;
    }
    return h;
}

/* Regularized incomplete beta function I_x(a,b). */
static double betainc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b)
                     + a * log(x) + b * log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double pairwise_sum(const double *a, long n) {
    if (n < 8) {
        double res = 0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    long n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

double npy_mean(const double *a, long n) {
    return pairwise_sum(a, n) / (double)n;
}

double pandas_groupby_sum(const double *a, int n) {
    double sumx = 0.0, compensation = 0.0;
    for (int i = 0; i < n; i++) {
        double y = a[i] - compensation;
        double t = sumx + y;
        compensation = t - sumx - y;
        sumx = t;
    }
    return sumx;
}

double pandas_groupby_mean(const double *a, int n) {
    return pandas_groupby_sum(a, n) / (double)n;
}

double norm_sf(double z) {
    return 0.5 * erfc(z / sqrt(2.0));
}

double chi2_sf(double x, double df) {
    if (x < 0.0) return 1.0;
    return gammaq(df / 2.0, x / 2.0);
}

static double student_t_cdf(double t, double df) {
    double x = df / (df + t * t);
    double ib = betainc(df / 2.0, 0.5, x);
    return (t > 0.0) ? (1.0 - 0.5 * ib) : (0.5 * ib);
}

double t_sf(double t, double df) {
    return student_t_cdf(-t, df);
}
