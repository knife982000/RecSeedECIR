/* analysis_core.c -- shared statistical analysis routines (C port of
 * analyze.py's analyses, CSV outputs only) used by both analyze.c (full
 * population) and analyze_per_group.c (per user-popularity-segment).
 * Threaded with pthreads on the O(n_configs^2) and O(n_instances^2) loops.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <pthread.h>

#include "csvio.h"
#include "groupdata.h"
#include "stats.h"
#include "specialfunc.h"
#include "threadpool.h"
#include "util.h"
#include "analysis_core.h"

/* ───────────────────────── generic helpers ───────────────────────── */

typedef struct { long *uid; double *val; int n; } Series;

static void series_free(Series *s) { if (!s) return; free(s->uid); free(s->val); }

/* Per-user mean across all seeds for one config/split/metric, i.e.
 * pd.concat(per-seed series).groupby(level=0).mean(). A user_id can appear
 * more than once per seed's CSV (sequential models like BERT4Rec/SASRec
 * emit one row per evaluation window, not one row per user), so this
 * averages over every individual instance from every seed for that user
 * -- not just one arbitrary occurrence -- exactly matching pandas'
 * groupby(level=0).mean() over the concatenated (possibly duplicate-
 * indexed) per-seed series. The output has one row per user_id in the
 * UNION of all seeds' uids (matching pd.concat's union semantics), not
 * per raw row. */
static Series user_mean_over_seeds(ConfigEntry *ce, int use_val, const char *metric) {
    Series out = {0};
    if (ce->n_seeds == 0) return out;

    CsvTable **tabs = malloc((size_t)ce->n_seeds * sizeof(CsvTable *));
    UidRun **runs = malloc((size_t)ce->n_seeds * sizeof(UidRun *));
    int *n_runs = malloc((size_t)ce->n_seeds * sizeof(int));
    int *mcols = malloc((size_t)ce->n_seeds * sizeof(int));
    for (int s = 0; s < ce->n_seeds; s++) {
        tabs[s] = use_val ? ce->seeds[s].val : ce->seeds[s].test;
        runs[s] = csv_table_build_uid_runs(tabs[s], &n_runs[s]);
        mcols[s] = csv_table_find_col(tabs[s], metric);
    }

    /* Union of unique uids across all seeds (k-way merge over each seed's
     * sorted unique-uid run list). */
    int *idx = calloc((size_t)ce->n_seeds, sizeof(int));
    int cap = 1024, n = 0;
    long *union_uid = malloc((size_t)cap * sizeof(long));
    for (;;) {
        long minval = LONG_MAX;
        for (int s = 0; s < ce->n_seeds; s++)
            if (idx[s] < n_runs[s] && runs[s][idx[s]].uid < minval) minval = runs[s][idx[s]].uid;
        if (minval == LONG_MAX) break;
        if (n >= cap) { cap *= 2; union_uid = realloc(union_uid, (size_t)cap * sizeof(long)); }
        union_uid[n++] = minval;
        for (int s = 0; s < ce->n_seeds; s++)
            if (idx[s] < n_runs[s] && runs[s][idx[s]].uid == minval) idx[s]++;
    }
    free(idx);

    out.n = n;
    out.uid = malloc((size_t)n * sizeof(long));
    out.val = malloc((size_t)n * sizeof(double));

    int buf_cap = 256;
    double *buf = malloc((size_t)buf_cap * sizeof(double));
    for (int i = 0; i < n; i++) {
        long uid = union_uid[i];
        int cnt = 0;
        for (int s = 0; s < ce->n_seeds; s++) {
            if (mcols[s] < 0) continue;
            int r = uid_run_find(runs[s], n_runs[s], uid);
            if (r < 0) continue;
            int start = runs[s][r].start, len = runs[s][r].len;
            if (cnt + len > buf_cap) {
                while (cnt + len > buf_cap) buf_cap *= 2;
                buf = realloc(buf, (size_t)buf_cap * sizeof(double));
            }
            for (int o = 0; o < len; o++) {
                double v = tabs[s]->col[mcols[s]][start + o];
                if (!isnan(v)) buf[cnt++] = v;
            }
        }
        out.uid[i] = uid;
        /* matches pandas pd.concat(seed_series).groupby(level=0).mean(),
         * which uses its own compensated summation (see
         * specialfunc.h:pandas_groupby_mean), not numpy's pairwise_sum. */
        out.val[i] = (cnt > 0) ? pandas_groupby_mean(buf, cnt) : NAN;
    }
    free(buf);
    free(union_uid);
    for (int s = 0; s < ce->n_seeds; s++) free(runs[s]);
    free(runs); free(n_runs); free(mcols); free(tabs);
    return out;
}

/* Merge-intersects two sorted (uid,val) series; allocates and fills xa/xb
 * with the aligned values at the common uids. Returns the count. */
static int intersect_extract(const long *ua, const double *va, int na,
                              const long *ub, const double *vb, int nb,
                              double **xa_out, double **xb_out) {
    int cap = (na < nb) ? na : nb;
    double *xa = malloc((size_t)cap * sizeof(double));
    double *xb = malloc((size_t)cap * sizeof(double));
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (ua[i] == ub[j]) { xa[k] = va[i]; xb[k] = vb[j]; k++; i++; j++; }
        else if (ua[i] < ub[j]) i++;
        else j++;
    }
    *xa_out = xa; *xb_out = xb;
    return k;
}

/* Union of all seed numbers across all configs, sorted ascending. */
static int *collect_all_seeds(GroupData *g, int *n_out) {
    int cap = 64, n = 0;
    int *seeds = malloc((size_t)cap * sizeof(int));
    for (int ci = 0; ci < g->n_configs; ci++) {
        ConfigEntry *ce = &g->configs[ci];
        for (int s = 0; s < ce->n_seeds; s++) {
            int sn = ce->seeds[s].seed, found = 0;
            for (int k = 0; k < n; k++) if (seeds[k] == sn) { found = 1; break; }
            if (!found) {
                if (n >= cap) { cap *= 2; seeds = realloc(seeds, (size_t)cap * sizeof(int)); }
                seeds[n++] = sn;
            }
        }
    }
    for (int i = 1; i < n; i++) {
        int key = seeds[i], j = i - 1;
        while (j >= 0 && seeds[j] > key) { seeds[j + 1] = seeds[j]; j--; }
        seeds[j + 1] = key;
    }
    *n_out = n;
    return seeds;
}

static int config_find_seed(ConfigEntry *ce, int seed) {
    for (int s = 0; s < ce->n_seeds; s++) if (ce->seeds[s].seed == seed) return s;
    return -1;
}

/* ───────────────────── per-metric precomputed stats ───────────────── */

typedef struct {
    double **seed_val_mean;   /* [config][seed_idx] */
    double **seed_test_mean;  /* [config][seed_idx] */
    Series *val_mu;           /* [config] */
    Series *test_mu;          /* [config] */
} MetricStats;

static MetricStats build_metric_stats(GroupData *g, const char *metric) {
    MetricStats ms;
    ms.seed_val_mean = malloc((size_t)g->n_configs * sizeof(double *));
    ms.seed_test_mean = malloc((size_t)g->n_configs * sizeof(double *));
    ms.val_mu = malloc((size_t)g->n_configs * sizeof(Series));
    ms.test_mu = malloc((size_t)g->n_configs * sizeof(Series));

    for (int ci = 0; ci < g->n_configs; ci++) {
        ConfigEntry *ce = &g->configs[ci];
        ms.seed_val_mean[ci] = malloc((size_t)ce->n_seeds * sizeof(double));
        ms.seed_test_mean[ci] = malloc((size_t)ce->n_seeds * sizeof(double));
        for (int s = 0; s < ce->n_seeds; s++) {
            int vcol = csv_table_find_col(ce->seeds[s].val, metric);
            int tcol = csv_table_find_col(ce->seeds[s].test, metric);
            ms.seed_val_mean[ci][s] = ce->seeds[s].val->col_mean[vcol];
            ms.seed_test_mean[ci][s] = ce->seeds[s].test->col_mean[tcol];
        }
        ms.val_mu[ci] = user_mean_over_seeds(ce, 1, metric);
        ms.test_mu[ci] = user_mean_over_seeds(ce, 0, metric);
    }
    return ms;
}

static void free_metric_stats(MetricStats *ms, int n_configs) {
    for (int ci = 0; ci < n_configs; ci++) {
        free(ms->seed_val_mean[ci]);
        free(ms->seed_test_mean[ci]);
        series_free(&ms->val_mu[ci]);
        series_free(&ms->test_mu[ci]);
    }
    free(ms->seed_val_mean); free(ms->seed_test_mean);
    free(ms->val_mu); free(ms->test_mu);
}

/* "ndcg@10" -> "ndcgat10" (matches analyze.py's col.replace("@", "at")). */
static char *metric_slug(const char *metric) {
    size_t n = strlen(metric);
    char buf[64]; int o = 0;
    for (size_t i = 0; i < n && o < 60; i++) {
        if (metric[i] == '@') { buf[o++] = 'a'; buf[o++] = 't'; }
        else buf[o++] = metric[i];
    }
    buf[o] = '\0';
    return strdup(buf);
}

/* ───────────────────────── 1. seed consistency ───────────────────── */

/* Friedman test: does per-user metric distribution differ across seeds?
 * A user_id can appear more than once per seed's CSV (sequential models
 * like BERT4Rec/SASRec emit one row per evaluation window, not one row
 * per user); Python's version (analyze.py:analysis_seed_consistency)
 * reports the *unique*-user count via pandas Index.intersection (which
 * dedups even though the underlying indices have duplicates) but still
 * feeds every individual instance into friedmanchisquare via
 * `series.loc[common]`, relying on every seed having the same number of
 * instances for each common user so that instances line up positionally.
 * This mirrors that: n_users in the output is the unique-user count, but
 * the statistic is computed over every (user, instance) pair, matched
 * per-user by run position across seeds (using the per-user minimum
 * instance count across seeds, in case of a mismatch). */
static void run_seed_consistency(GroupData *g, char **metrics, int n_metrics,
                                  double alpha, const char *out_dir) {
    FILE *f = open_out(out_dir, "seed_consistency.csv");
    fprintf(f, "config,split,metric,n_seeds,n_users,chi2_stat,p_value,significant\n");

    for (int ci = 0; ci < g->n_configs; ci++) {
        ConfigEntry *ce = &g->configs[ci];
        if (ce->n_seeds < 2) continue;

        for (int sp = 0; sp < 2; sp++) {  /* 0=val, 1=test */
            const char *split_name = sp == 0 ? "val" : "test";

            CsvTable **tabs = malloc((size_t)ce->n_seeds * sizeof(CsvTable *));
            UidRun **runs = malloc((size_t)ce->n_seeds * sizeof(UidRun *));
            int *n_runs = malloc((size_t)ce->n_seeds * sizeof(int));
            for (int s = 0; s < ce->n_seeds; s++) {
                tabs[s] = sp == 0 ? ce->seeds[s].val : ce->seeds[s].test;
                runs[s] = csv_table_build_uid_runs(tabs[s], &n_runs[s]);
            }

            /* Unique-uid intersection across all seeds (ascending) --
             * matches pandas Index.intersection's dedup behaviour. */
            long *common = malloc((size_t)(n_runs[0] > 0 ? n_runs[0] : 1) * sizeof(long));
            int n_common = 0;
            for (int i = 0; i < n_runs[0]; i++) common[n_common++] = runs[0][i].uid;
            for (int s = 1; s < ce->n_seeds && n_common > 0; s++) {
                long *next = malloc((size_t)n_common * sizeof(long));
                int i = 0, j = 0, k = 0;
                while (i < n_common && j < n_runs[s]) {
                    if (common[i] == runs[s][j].uid) { next[k++] = common[i]; i++; j++; }
                    else if (common[i] < runs[s][j].uid) i++;
                    else j++;
                }
                free(common);
                common = next;
                n_common = k;
            }

            for (int m = 0; m < n_metrics; m++) {
                const char *metric = metrics[m];
                if (n_common < 2) continue;

                int *mcol = malloc((size_t)ce->n_seeds * sizeof(int));
                int ok = 1;
                for (int s = 0; s < ce->n_seeds; s++) {
                    mcol[s] = csv_table_find_col(tabs[s], metric);
                    if (mcol[s] < 0) ok = 0;
                }
                if (!ok) { free(mcol); continue; }

                /* Per-common-user instance count: min across seeds, so a
                 * per-seed mismatch can't read out of bounds. */
                int *lens = malloc((size_t)n_common * sizeof(int));
                int **starts = malloc((size_t)ce->n_seeds * sizeof(int *));
                for (int s = 0; s < ce->n_seeds; s++) starts[s] = malloc((size_t)n_common * sizeof(int));
                long total_blocks = 0;
                for (int u = 0; u < n_common; u++) {
                    int L = INT_MAX;
                    for (int s = 0; s < ce->n_seeds; s++) {
                        int r = uid_run_find(runs[s], n_runs[s], common[u]);
                        starts[s][u] = runs[s][r].start;
                        if (runs[s][r].len < L) L = runs[s][r].len;
                    }
                    lens[u] = L;
                    total_blocks += L;
                }

                double **blocks = malloc((size_t)total_blocks * sizeof(double *));
                int bi = 0;
                for (int u = 0; u < n_common; u++) {
                    for (int o = 0; o < lens[u]; o++) {
                        blocks[bi] = malloc((size_t)ce->n_seeds * sizeof(double));
                        for (int s = 0; s < ce->n_seeds; s++)
                            blocks[bi][s] = tabs[s]->col[mcol[s]][starts[s][u] + o];
                        bi++;
                    }
                }

                double pval;
                double chi2 = friedman_test(blocks, (int)total_blocks, ce->n_seeds, &pval);
                fprintf(f, "%s,%s,%s,%d,%d,%.4f,%.17g,%s\n",
                        ce->name, split_name, metric, ce->n_seeds, n_common,
                        chi2, pval, (pval < alpha) ? "True" : "False");

                for (int i = 0; i < total_blocks; i++) free(blocks[i]);
                free(blocks);
                for (int s = 0; s < ce->n_seeds; s++) free(starts[s]);
                free(starts);
                free(lens);
                free(mcol);
            }

            free(common);
            for (int s = 0; s < ce->n_seeds; s++) free(runs[s]);
            free(runs);
            free(n_runs);
            free(tabs);
        }
    }
    fclose(f);
}

/* ─────────────────── 2. config comparison matrices ─────────────────── */

typedef struct {
    GroupData *g;
    MetricStats *ms;
    double alpha;
    int split;  /* 0=val, 1=test */
    int **cnt_r, **sig_r, **cnt_c, **sig_c;
} CompCtx;

static void comp_worker(int start, int end, int thread_id, void *vctx) {
    (void)thread_id;
    CompCtx *ctx = (CompCtx *)vctx;
    GroupData *g = ctx->g;
    int n = g->n_configs;

    for (int ci = start; ci < end; ci++) {
        ConfigEntry *ce_i = &g->configs[ci];
        double *seed_mean_i = (ctx->split == 0) ? ctx->ms->seed_val_mean[ci] : ctx->ms->seed_test_mean[ci];
        Series *mu_i = (ctx->split == 0) ? &ctx->ms->val_mu[ci] : &ctx->ms->test_mu[ci];

        for (int cj = 0; cj < n; cj++) {
            if (ci == cj) continue;
            ConfigEntry *ce_j = &g->configs[cj];
            double *seed_mean_j = (ctx->split == 0) ? ctx->ms->seed_val_mean[cj] : ctx->ms->seed_test_mean[cj];
            Series *mu_j = (ctx->split == 0) ? &ctx->ms->val_mu[cj] : &ctx->ms->test_mu[cj];

            int n_r = 0, n_c = 0;
            for (int si = 0; si < ce_i->n_seeds; si++)
                for (int sj = 0; sj < ce_j->n_seeds; sj++) {
                    if (seed_mean_i[si] > seed_mean_j[sj]) n_r++;
                    if (seed_mean_j[sj] > seed_mean_i[si]) n_c++;
                }
            ctx->cnt_r[ci][cj] = n_r;
            ctx->cnt_c[ci][cj] = n_c;

            double *xi, *xj;
            int n_common = intersect_extract(mu_i->uid, mu_i->val, mu_i->n,
                                              mu_j->uid, mu_j->val, mu_j->n, &xi, &xj);
            if (n_common > 0) {
                double p_r, p_c;
                wilcoxon_greater(xi, xj, n_common, &p_r);
                wilcoxon_greater(xj, xi, n_common, &p_c);
                ctx->sig_r[ci][cj] = (p_r < ctx->alpha) ? 1 : 0;
                ctx->sig_c[ci][cj] = (p_c < ctx->alpha) ? 1 : 0;
            }
            free(xi); free(xj);
        }
    }
}

static void write_matrix_csv(const char *out_dir, const char *fname,
                              GroupData *g, int **mat) {
    FILE *f = open_out(out_dir, fname);
    for (int c = 0; c < g->n_configs; c++) fprintf(f, ",%s", g->configs[c].name);
    fprintf(f, "\n");
    for (int ci = 0; ci < g->n_configs; ci++) {
        fprintf(f, "%s", g->configs[ci].name);
        for (int cj = 0; cj < g->n_configs; cj++) fprintf(f, ",%d", mat[ci][cj]);
        fprintf(f, "\n");
    }
    fclose(f);
}

static void run_comparison_matrices(GroupData *g, MetricStats *ms, const char *metric,
                                     double alpha, int n_threads, const char *out_dir) {
    int n = g->n_configs;
    char *slug = metric_slug(metric);

    for (int split = 0; split < 2; split++) {
        const char *split_name = split == 0 ? "val" : "test";
        CompCtx ctx;
        ctx.g = g; ctx.ms = ms; ctx.alpha = alpha; ctx.split = split;
        ctx.cnt_r = malloc((size_t)n * sizeof(int *));
        ctx.sig_r = malloc((size_t)n * sizeof(int *));
        ctx.cnt_c = malloc((size_t)n * sizeof(int *));
        ctx.sig_c = malloc((size_t)n * sizeof(int *));
        for (int i = 0; i < n; i++) {
            ctx.cnt_r[i] = calloc((size_t)n, sizeof(int));
            ctx.sig_r[i] = calloc((size_t)n, sizeof(int));
            ctx.cnt_c[i] = calloc((size_t)n, sizeof(int));
            ctx.sig_c[i] = calloc((size_t)n, sizeof(int));
        }

        parallel_for(n, n_threads, comp_worker, &ctx);

        char fname[256];
        snprintf(fname, sizeof(fname), "comparison_%s_row_higher_%s_count.csv", split_name, slug);
        write_matrix_csv(out_dir, fname, g, ctx.cnt_r);
        snprintf(fname, sizeof(fname), "comparison_%s_row_higher_%s_sig.csv", split_name, slug);
        write_matrix_csv(out_dir, fname, g, ctx.sig_r);
        snprintf(fname, sizeof(fname), "comparison_%s_col_higher_%s_count.csv", split_name, slug);
        write_matrix_csv(out_dir, fname, g, ctx.cnt_c);
        snprintf(fname, sizeof(fname), "comparison_%s_col_higher_%s_sig.csv", split_name, slug);
        write_matrix_csv(out_dir, fname, g, ctx.sig_c);

        for (int i = 0; i < n; i++) { free(ctx.cnt_r[i]); free(ctx.sig_r[i]); free(ctx.cnt_c[i]); free(ctx.sig_c[i]); }
        free(ctx.cnt_r); free(ctx.sig_r); free(ctx.cnt_c); free(ctx.sig_c);
    }
    free(slug);
}

/* ─────────────────── 3. val→test generalisation matrix ─────────────── */

typedef struct {
    GroupData *g;
    const char *metric;
    double alpha;
    int **a_mat, **b_mat, **c_mat;
} CrossCtx;

static void cross_worker(int start, int end, int thread_id, void *vctx) {
    (void)thread_id;
    CrossCtx *ctx = (CrossCtx *)vctx;
    GroupData *g = ctx->g;
    int n = g->n_configs;

    for (int ci = start; ci < end; ci++) {
        ConfigEntry *ce_i = &g->configs[ci];
        for (int cj = 0; cj < n; cj++) {
            if (ci == cj) continue;
            ConfigEntry *ce_j = &g->configs[cj];

            for (int si = 0; si < ce_i->n_seeds; si++) {
                int vcol_i = csv_table_find_col(ce_i->seeds[si].val, ctx->metric);
                int tcol_i = csv_table_find_col(ce_i->seeds[si].test, ctx->metric);
                for (int sj = 0; sj < ce_j->n_seeds; sj++) {
                    int vcol_j = csv_table_find_col(ce_j->seeds[sj].val, ctx->metric);
                    int tcol_j = csv_table_find_col(ce_j->seeds[sj].test, ctx->metric);

                    /* val_higher/test_higher mirror Python's
                     * `xi.loc[xi.index.intersection(xj.index)].mean()`:
                     * when (as here) every seed/config shares the identical
                     * uid set *and* file row order, pandas' Index.intersection
                     * takes a fast path returning that shared order
                     * unchanged (not sorted), so the comparison reduces to
                     * the whole-column file-order means -- already cached
                     * in col_mean, avoiding a redundant intersection. */
                    int val_higher = ce_i->seeds[si].val->col_mean[vcol_i] >
                                      ce_j->seeds[sj].val->col_mean[vcol_j];
                    if (val_higher) ctx->a_mat[ci][cj]++;

                    int test_higher = ce_i->seeds[si].test->col_mean[tcol_i] >
                                       ce_j->seeds[sj].test->col_mean[tcol_j];
                    if (val_higher && test_higher) ctx->b_mat[ci][cj]++;

                    /* The Wilcoxon test only needs correct (uid-matched)
                     * pairing, not a particular order, so the sorted-uid
                     * intersection used here is fine regardless. */
                    double *xv, *yv;
                    int nv = intersect_extract(ce_i->seeds[si].val->uid, ce_i->seeds[si].val->col[vcol_i],
                                                ce_i->seeds[si].val->n_rows,
                                                ce_j->seeds[sj].val->uid, ce_j->seeds[sj].val->col[vcol_j],
                                                ce_j->seeds[sj].val->n_rows, &xv, &yv);
                    double *xt, *yt;
                    int nt = intersect_extract(ce_i->seeds[si].test->uid, ce_i->seeds[si].test->col[tcol_i],
                                                ce_i->seeds[si].test->n_rows,
                                                ce_j->seeds[sj].test->uid, ce_j->seeds[sj].test->col[tcol_j],
                                                ce_j->seeds[sj].test->n_rows, &xt, &yt);

                    if (nv > 0 && nt > 0) {
                        double p_v, p_t;
                        wilcoxon_greater(xv, yv, nv, &p_v);
                        wilcoxon_greater(xt, yt, nt, &p_t);
                        if (p_v < ctx->alpha && p_t < ctx->alpha) ctx->c_mat[ci][cj]++;
                    }
                    free(xv); free(yv); free(xt); free(yt);
                }
            }
        }
    }
}

static void run_cross_split_matrix(GroupData *g, const char *metric, double alpha,
                                    int n_threads, const char *out_dir) {
    int n = g->n_configs;
    char *slug = metric_slug(metric);

    CrossCtx ctx;
    ctx.g = g; ctx.metric = metric; ctx.alpha = alpha;
    ctx.a_mat = malloc((size_t)n * sizeof(int *));
    ctx.b_mat = malloc((size_t)n * sizeof(int *));
    ctx.c_mat = malloc((size_t)n * sizeof(int *));
    for (int i = 0; i < n; i++) {
        ctx.a_mat[i] = calloc((size_t)n, sizeof(int));
        ctx.b_mat[i] = calloc((size_t)n, sizeof(int));
        ctx.c_mat[i] = calloc((size_t)n, sizeof(int));
    }

    parallel_for(n, n_threads, cross_worker, &ctx);

    char fname[256];
    snprintf(fname, sizeof(fname), "cross_split_n_val_higher_%s.csv", slug);
    write_matrix_csv(out_dir, fname, g, ctx.a_mat);
    snprintf(fname, sizeof(fname), "cross_split_n_both_higher_%s.csv", slug);
    write_matrix_csv(out_dir, fname, g, ctx.b_mat);
    snprintf(fname, sizeof(fname), "cross_split_n_both_sig_%s.csv", slug);
    write_matrix_csv(out_dir, fname, g, ctx.c_mat);

    for (int i = 0; i < n; i++) { free(ctx.a_mat[i]); free(ctx.b_mat[i]); free(ctx.c_mat[i]); }
    free(ctx.a_mat); free(ctx.b_mat); free(ctx.c_mat);
    free(slug);
}

/* ───────────────────── 4. rank correlation / regret / etc ───────────── */

/* {value, original_index} pair used for stable descending sort (mirrors
 * Python's sorted(..., key=..., reverse=True), which keeps tied elements
 * in their original relative order). */
typedef struct { double val; int idx; } VIdx;
static int cmp_vidx_desc_stable(const void *a, const void *b) {
    const VIdx *va = a, *vb = b;
    if (va->val != vb->val) return (va->val < vb->val) - (va->val > vb->val);
    return va->idx - vb->idx;
}

static void run_seed_rank_correlation(GroupData *g, MetricStats *ms, const int *all_seeds,
                                       int n_all_seeds, const char *metric, const char *out_dir) {
    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "seed_rank_correlation_%s.csv", slug);
    FILE *f = open_out(out_dir, fname);
    fprintf(f, "seed_i,seed_j,split,spearman_rho,p_value,n_configs\n");

    double *vec_i = malloc((size_t)g->n_configs * sizeof(double));
    double *vec_j = malloc((size_t)g->n_configs * sizeof(double));

    const char *split_names[2] = {"val", "test"};
    for (int sp = 0; sp < 2; sp++) {
        double **seed_mean = (sp == 0) ? ms->seed_val_mean : ms->seed_test_mean;
        for (int a = 0; a < n_all_seeds; a++) {
            int s_i = all_seeds[a];
            for (int b = a + 1; b < n_all_seeds; b++) {
                int s_j = all_seeds[b];
                int n = 0;
                for (int ci = 0; ci < g->n_configs; ci++) {
                    int idx_i = config_find_seed(&g->configs[ci], s_i);
                    int idx_j = config_find_seed(&g->configs[ci], s_j);
                    if (idx_i < 0 || idx_j < 0) continue;
                    vec_i[n] = seed_mean[ci][idx_i];
                    vec_j[n] = seed_mean[ci][idx_j];
                    n++;
                }
                if (n < 3) continue;
                double p;
                double rho = spearman_corr(vec_i, vec_j, n, &p);
                fprintf(f, "%d,%d,%s,%.4f,%.17g,%d\n", s_i, s_j, split_names[sp], rho, p, n);
            }
        }
    }

    free(vec_i); free(vec_j);
    fclose(f);
    free(slug);
}

static void run_rank_correlation(GroupData *g, MetricStats *ms, const int *all_seeds,
                                  int n_all_seeds, const char *metric, const char *out_dir) {
    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "rank_correlation_%s.csv", slug);
    FILE *f = open_out(out_dir, fname);
    fprintf(f, "seed,spearman_rho,p_value,n_configs\n");

    double *val_m = malloc((size_t)g->n_configs * sizeof(double));
    double *test_m = malloc((size_t)g->n_configs * sizeof(double));

    for (int si = 0; si < n_all_seeds; si++) {
        int seed = all_seeds[si];
        int n = 0;
        for (int ci = 0; ci < g->n_configs; ci++) {
            int sidx = config_find_seed(&g->configs[ci], seed);
            if (sidx < 0) continue;
            val_m[n] = ms->seed_val_mean[ci][sidx];
            test_m[n] = ms->seed_test_mean[ci][sidx];
            n++;
        }
        if (n < 3) continue;
        double p;
        double rho = spearman_corr(val_m, test_m, n, &p);
        fprintf(f, "%d,%.4f,%.17g,%d\n", seed, rho, p, n);
    }
    free(val_m); free(test_m);
    fclose(f);
    free(slug);
}

static void run_regret(GroupData *g, MetricStats *ms, const int *all_seeds, int n_all_seeds,
                        const char *metric, const char *out_dir) {
    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "regret_%s.csv", slug);
    FILE *f = open_out(out_dir, fname);
    fprintf(f, "seed,best_val_config,val_score,test_score_chosen,test_score_oracle,absolute_regret,relative_regret_pct\n");

    for (int si = 0; si < n_all_seeds; si++) {
        int seed = all_seeds[si];
        int n = 0, chosen_ci = -1; double best_val = -INFINITY, oracle = -INFINITY;
        double chosen_test = 0.0, chosen_val = 0.0;
        for (int ci = 0; ci < g->n_configs; ci++) {
            int sidx = config_find_seed(&g->configs[ci], seed);
            if (sidx < 0) continue;
            n++;
            double v = ms->seed_val_mean[ci][sidx], t = ms->seed_test_mean[ci][sidx];
            if (v > best_val) { best_val = v; chosen_ci = ci; chosen_val = v; chosen_test = t; }
            if (t > oracle) oracle = t;
        }
        if (n < 2 || chosen_ci < 0) continue;
        double abs_regret = oracle - chosen_test;
        double rel_regret = (oracle > 0.0) ? 100.0 * abs_regret / oracle : 0.0;
        fprintf(f, "%d,%s,%.6f,%.6f,%.6f,%.6f,%.4f\n", seed, g->configs[chosen_ci].name,
                chosen_val, chosen_test, oracle, abs_regret, rel_regret);
    }
    fclose(f);
    free(slug);
}

static void run_cross_regret(GroupData *g, MetricStats *ms, const int *all_seeds, int n_all_seeds,
                              const char *metric, const char *out_dir) {
    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "cross_regret_%s.csv", slug);
    FILE *f = open_out(out_dir, fname);
    /* Includes s_sel == s_eval rows: val->val regret is 0 there by construction;
     * val->test regret equals the standard single-seed oracle regret. */
    fprintf(f, "selection_seed,eval_seed,chosen_config,val_score_sel,val_score_eval,test_score_eval,"
               "val_oracle,test_oracle,val_val_abs_regret,val_test_abs_regret,"
               "val_val_rel_regret_pct,val_test_rel_regret_pct\n");

    for (int a = 0; a < n_all_seeds; a++) {
        int s_sel = all_seeds[a];
        int n_sel = 0, chosen_ci = -1; double best_val = -INFINITY, val_score_sel = 0.0;
        for (int ci = 0; ci < g->n_configs; ci++) {
            int sidx = config_find_seed(&g->configs[ci], s_sel);
            if (sidx < 0) continue;
            n_sel++;
            double v = ms->seed_val_mean[ci][sidx];
            if (v > best_val) { best_val = v; chosen_ci = ci; val_score_sel = v; }
        }
        if (n_sel < 2 || chosen_ci < 0) continue;

        for (int b = 0; b < n_all_seeds; b++) {
            int s_eval = all_seeds[b];
            int n_val_eval = 0, n_test_eval = 0;
            double val_oracle = -INFINITY, test_oracle = -INFINITY;
            int chosen_sidx = config_find_seed(&g->configs[chosen_ci], s_eval);
            for (int ci = 0; ci < g->n_configs; ci++) {
                int sidx = config_find_seed(&g->configs[ci], s_eval);
                if (sidx < 0) continue;
                n_val_eval++; n_test_eval++;
                if (ms->seed_val_mean[ci][sidx] > val_oracle) val_oracle = ms->seed_val_mean[ci][sidx];
                if (ms->seed_test_mean[ci][sidx] > test_oracle) test_oracle = ms->seed_test_mean[ci][sidx];
            }
            if (chosen_sidx < 0 || n_val_eval < 2 || n_test_eval < 2) continue;

            double val_chosen = ms->seed_val_mean[chosen_ci][chosen_sidx];
            double test_chosen = ms->seed_test_mean[chosen_ci][chosen_sidx];
            double vv_abs = val_oracle - val_chosen, vt_abs = test_oracle - test_chosen;
            double vv_rel = (val_oracle > 0.0) ? 100.0 * vv_abs / val_oracle : 0.0;
            double vt_rel = (test_oracle > 0.0) ? 100.0 * vt_abs / test_oracle : 0.0;

            fprintf(f, "%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f\n",
                    s_sel, s_eval, g->configs[chosen_ci].name, val_score_sel, val_chosen, test_chosen,
                    val_oracle, test_oracle, vv_abs, vt_abs, vv_rel, vt_rel);
        }
    }
    fclose(f);
    free(slug);
}

static void run_topk_overlap(GroupData *g, MetricStats *ms, const int *all_seeds, int n_all_seeds,
                              const char *metric, const char *out_dir) {
    int ks[3] = {1, 3, 5};
    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "topk_overlap_%s.csv", slug);
    FILE *f = open_out(out_dir, fname);
    fprintf(f, "seed,top1_overlap,top3_overlap,top5_overlap\n");

    VIdx *val_v = malloc((size_t)g->n_configs * sizeof(VIdx));
    VIdx *test_v = malloc((size_t)g->n_configs * sizeof(VIdx));

    for (int si = 0; si < n_all_seeds; si++) {
        int seed = all_seeds[si];
        int n = 0;
        for (int ci = 0; ci < g->n_configs; ci++) {
            int sidx = config_find_seed(&g->configs[ci], seed);
            if (sidx < 0) continue;
            val_v[n].val = ms->seed_val_mean[ci][sidx]; val_v[n].idx = n;
            test_v[n].val = ms->seed_test_mean[ci][sidx]; test_v[n].idx = n;
            n++;
        }
        if (n < 5) continue;

        VIdx *val_sorted = malloc((size_t)n * sizeof(VIdx));
        VIdx *test_sorted = malloc((size_t)n * sizeof(VIdx));
        memcpy(val_sorted, val_v, (size_t)n * sizeof(VIdx));
        memcpy(test_sorted, test_v, (size_t)n * sizeof(VIdx));
        qsort(val_sorted, (size_t)n, sizeof(VIdx), cmp_vidx_desc_stable);
        qsort(test_sorted, (size_t)n, sizeof(VIdx), cmp_vidx_desc_stable);

        fprintf(f, "%d", seed);
        for (int kk = 0; kk < 3; kk++) {
            int k = ks[kk], overlap = 0;
            for (int a = 0; a < k; a++)
                for (int b = 0; b < k; b++)
                    if (val_sorted[a].idx == test_sorted[b].idx) { overlap++; break; }
            fprintf(f, ",%.4f", (double)overlap / k);
        }
        fprintf(f, "\n");
        free(val_sorted); free(test_sorted);
    }
    free(val_v); free(test_v);
    fclose(f);
    free(slug);
}

/* ───────────────────── 5. pairwise instance comparison ──────────────── */

typedef struct { int config_idx, seed_idx; } Instance;

typedef struct {
    GroupData *g;
    Instance *insts;
    int n_insts;
    const char *metric;
    double alpha;
    FILE **thread_files;  /* one temp file per thread, concatenated at the end */
} PairCtx;

static void write_pairwise_row(FILE *f, ConfigEntry *ce1, SeedEntry *s1,
                                ConfigEntry *ce2, SeedEntry *s2,
                                double mean_val1, double mean_val2,
                                double mean_test1, double mean_test2,
                                double w_v, double p_v, double w_t, double p_t, double alpha) {
    char w_v_str[32], w_t_str[32];
    if (isnan(w_v)) w_v_str[0] = '\0'; else snprintf(w_v_str, sizeof(w_v_str), "%.2f", w_v);
    if (isnan(w_t)) w_t_str[0] = '\0'; else snprintf(w_t_str, sizeof(w_t_str), "%.2f", w_t);
    fprintf(f, "%s,%d,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.6g,%s,%s,%.6g,%s\n",
            ce1->name, s1->seed, ce2->name, s2->seed,
            mean_val1, mean_val2, mean_test1, mean_test2,
            mean_val1 - mean_val2, mean_test1 - mean_test2,
            w_v_str, p_v, (p_v < alpha) ? "True" : "False",
            w_t_str, p_t, (p_t < alpha) ? "True" : "False");
}

static void pair_worker2(int start, int end, int thread_id, void *vctx) {
    PairCtx *ctx = (PairCtx *)vctx;
    FILE *f = ctx->thread_files[thread_id];

    for (int i = start; i < end; i++) {
        Instance i1 = ctx->insts[i];
        ConfigEntry *ce1 = &ctx->g->configs[i1.config_idx];
        SeedEntry *s1 = &ce1->seeds[i1.seed_idx];
        int vcol1 = csv_table_find_col(s1->val, ctx->metric);
        int tcol1 = csv_table_find_col(s1->test, ctx->metric);
        double mean_val1 = s1->val->col_mean[vcol1];
        double mean_test1 = s1->test->col_mean[tcol1];

        for (int j = i + 1; j < ctx->n_insts; j++) {
            Instance i2 = ctx->insts[j];
            ConfigEntry *ce2 = &ctx->g->configs[i2.config_idx];
            SeedEntry *s2 = &ce2->seeds[i2.seed_idx];
            int vcol2 = csv_table_find_col(s2->val, ctx->metric);
            int tcol2 = csv_table_find_col(s2->test, ctx->metric);
            double mean_val2 = s2->val->col_mean[vcol2];
            double mean_test2 = s2->test->col_mean[tcol2];

            double *xv, *yv;
            int nv = intersect_extract(s1->val->uid, s1->val->col[vcol1], s1->val->n_rows,
                                        s2->val->uid, s2->val->col[vcol2], s2->val->n_rows, &xv, &yv);
            double *xt, *yt;
            int nt = intersect_extract(s1->test->uid, s1->test->col[tcol1], s1->test->n_rows,
                                        s2->test->uid, s2->test->col[tcol2], s2->test->n_rows, &xt, &yt);

            double w_v = NAN, p_v = NAN, w_t = NAN, p_t = NAN;
            if (nv > 0) w_v = wilcoxon_greater(xv, yv, nv, &p_v);
            if (nt > 0) w_t = wilcoxon_greater(xt, yt, nt, &p_t);

            write_pairwise_row(f, ce1, s1, ce2, s2, mean_val1, mean_val2, mean_test1, mean_test2,
                                w_v, p_v, w_t, p_t, ctx->alpha);

            free(xv); free(yv); free(xt); free(yt);
        }
    }
}

static void run_pairwise_comparison(GroupData *g, const char *metric, double alpha,
                                     int n_threads, const char *out_dir) {
    int n_insts = 0;
    for (int ci = 0; ci < g->n_configs; ci++) n_insts += g->configs[ci].n_seeds;
    Instance *insts = malloc((size_t)n_insts * sizeof(Instance));
    int k = 0;
    for (int ci = 0; ci < g->n_configs; ci++)
        for (int si = 0; si < g->configs[ci].n_seeds; si++) insts[k++] = (Instance){ci, si};

    if (n_threads < 1) n_threads = 1;
    /* Use thread-local temp files (one row range each) to avoid locking,
     * concatenated into the final CSV afterward, preserving canonical
     * (i<j) row order since chunks are contiguous ranges of i. */
    char tmp_dir[4096];
    snprintf(tmp_dir, sizeof(tmp_dir), "%s/.pairwise_tmp", out_dir);
    mkdir_p(tmp_dir);

    PairCtx ctx;
    ctx.g = g; ctx.insts = insts; ctx.n_insts = n_insts; ctx.metric = metric; ctx.alpha = alpha;
    int actual_threads = (n_threads > n_insts) ? n_insts : n_threads;
    if (actual_threads < 1) actual_threads = 1;
    ctx.thread_files = malloc((size_t)actual_threads * sizeof(FILE *));
    char paths[256][4096];
    for (int t = 0; t < actual_threads; t++) {
        snprintf(paths[t], sizeof(paths[t]), "%s/part_%d.csv", tmp_dir, t);
        ctx.thread_files[t] = fopen(paths[t], "w");
    }

    parallel_for(n_insts, actual_threads, pair_worker2, &ctx);

    for (int t = 0; t < actual_threads; t++) fclose(ctx.thread_files[t]);

    char *slug = metric_slug(metric);
    char fname[256]; snprintf(fname, sizeof(fname), "pairwise_%s.csv", slug);
    FILE *out = open_out(out_dir, fname);
    fprintf(out, "conf1,seed1,conf2,seed2,val_mean_c1,val_mean_c2,test_mean_c1,test_mean_c2,"
                 "val_diff,test_diff,W_val,p_val,sig_val,W_test,p_test,sig_test\n");
    char buf[8192];
    for (int t = 0; t < actual_threads; t++) {
        FILE *in = fopen(paths[t], "r");
        size_t nr;
        while ((nr = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, nr, out);
        fclose(in);
        remove(paths[t]);
    }
    fclose(out);
    remove(tmp_dir);

    free(slug);
    free(ctx.thread_files);
    free(insts);
}


/* ───────────────────────── top-level entry point ─────────────────────── */

void analyze_full_group(GroupData *g, char **metrics, int n_metrics,
                         double alpha, int n_threads, const char *out_dir) {
    printf("  Configs: %d | threads: %d\n", g->n_configs, n_threads);
    printf("  [1] Seed consistency ...\n");
    run_seed_consistency(g, metrics, n_metrics, alpha, out_dir);

    int n_all_seeds;
    int *all_seeds = collect_all_seeds(g, &n_all_seeds);

    for (int m = 0; m < n_metrics; m++) {
        const char *metric = metrics[m];
        if (csv_table_find_col(g->configs[0].seeds[0].test, metric) < 0) {
            printf("  Metric %s not found, skipping.\n", metric);
            continue;
        }
        printf("  [2] Comparison matrices (%s) ...\n", metric);
        MetricStats ms = build_metric_stats(g, metric);
        run_comparison_matrices(g, &ms, metric, alpha, n_threads, out_dir);

        printf("  [3] Cross-split matrix (%s) ...\n", metric);
        run_cross_split_matrix(g, metric, alpha, n_threads, out_dir);

        printf("  [4] Rank correlation / regret / topk (%s) ...\n", metric);
        run_rank_correlation(g, &ms, all_seeds, n_all_seeds, metric, out_dir);
        run_seed_rank_correlation(g, &ms, all_seeds, n_all_seeds, metric, out_dir);
        run_regret(g, &ms, all_seeds, n_all_seeds, metric, out_dir);
        run_cross_regret(g, &ms, all_seeds, n_all_seeds, metric, out_dir);
        run_topk_overlap(g, &ms, all_seeds, n_all_seeds, metric, out_dir);

        printf("  [5] Pairwise comparison (%s) ...\n", metric);
        run_pairwise_comparison(g, metric, alpha, n_threads, out_dir);

        free_metric_stats(&ms, g->n_configs);
    }
    free(all_seeds);
    printf("  Saved to: %s/\n", out_dir);
}
