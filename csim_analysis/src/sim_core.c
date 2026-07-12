#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <dirent.h>
#include <sys/stat.h>

#include "sim_core.h"
#include "recsio.h"
#include "specialfunc.h"
#include "threadpool.h"
#include "util.h"

/* -------------------------------------------------------------------------
 * Directory utilities
 * ---------------------------------------------------------------------- */

static int cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int is_dir(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return S_ISDIR(st.st_mode);
}

static int has_recs_files(const char *path) {
    DIR *d = opendir(path);
    if (!d) return 0;
    struct dirent *ent;
    int found = 0;
    while (!found && (ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "recs_", 5) == 0 &&
            strstr(ent->d_name, "_seed_") &&
            strstr(ent->d_name, ".csv"))
            found = 1;
    }
    closedir(d);
    return found;
}

char **discover_configs(const char *group_dir, int *n_out) {
    DIR *d = opendir(group_dir);
    if (!d) { *n_out = 0; return NULL; }

    int cap = 64, n = 0;
    char **names = malloc((size_t)cap * sizeof(char *));
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char full[4096];
        snprintf(full, sizeof(full), "%s/%s", group_dir, ent->d_name);
        if (!is_dir(full)) continue;
        if (!has_recs_files(full)) continue;
        if (n >= cap) { cap *= 2; names = realloc(names, (size_t)cap * sizeof(char *)); }
        names[n++] = strdup(ent->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof(char *), cmp_str);
    *n_out = n;
    return names;
}

char **discover_groups(const char *results_dir, const char *model_filter,
                       const char *dataset_filter, int *n_out) {
    DIR *d = opendir(results_dir);
    if (!d) { *n_out = 0; return NULL; }

    int cap = 64, n = 0;
    char **all = malloc((size_t)cap * sizeof(char *));
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char full[4096];
        snprintf(full, sizeof(full), "%s/%s", results_dir, ent->d_name);
        if (!is_dir(full)) continue;
        if (n >= cap) { cap *= 2; all = realloc(all, (size_t)cap * sizeof(char *)); }
        all[n++] = strdup(ent->d_name);
    }
    closedir(d);
    qsort(all, (size_t)n, sizeof(char *), cmp_str);

    char **groups = malloc((size_t)n * sizeof(char *));
    int ng = 0;
    for (int i = 0; i < n; i++) {
        const char *name = all[i];
        const char *us1  = strchr(name, '_');
        if (!us1) { free(all[i]); continue; }
        size_t      model_len = (size_t)(us1 - name);
        const char *rest      = us1 + 1;
        const char *us2       = strchr(rest, '_');
        size_t      ds_len    = us2 ? (size_t)(us2 - rest) : strlen(rest);

        int model_ok = 1, ds_ok = 1;
        if (model_filter && model_filter[0])
            model_ok = (strlen(model_filter) == model_len &&
                        strncmp(name, model_filter, model_len) == 0);
        if (dataset_filter && dataset_filter[0])
            ds_ok = (strlen(dataset_filter) == ds_len &&
                     strncmp(rest, dataset_filter, ds_len) == 0);

        if (model_ok && ds_ok) groups[ng++] = all[i];
        else                    free(all[i]);
    }
    free(all);
    *n_out = ng;
    return groups;
}

void free_string_list(char **list, int n) {
    for (int i = 0; i < n; i++) free(list[i]);
    free(list);
}

/* -------------------------------------------------------------------------
 * Agreement metrics (per-user)
 * ---------------------------------------------------------------------- */

static double jaccard_at_k(const long *a, const long *b, int k) {
    int inter = 0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            if (a[i] == b[j]) { inter++; break; }
    int un = 2 * k - inter;
    if (un == 0) return 1.0;
    return (double)inter / un;
}

static double average_overlap(const long *a, const long *b, int k) {
    double total = 0.0;
    for (int depth = 1; depth <= k; depth++) {
        int inter = 0;
        for (int i = 0; i < depth; i++)
            for (int j = 0; j < depth; j++)
                if (a[i] == b[j]) { inter++; break; }
        total += (double)inter / depth;
    }
    return total / k;
}

/* -------------------------------------------------------------------------
 * Item exposure: per-seed unique items → count across seeds
 * ---------------------------------------------------------------------- */

typedef struct { long id; char str[ITEM_STR_LEN]; } ItemIdStr;

static int cmp_itemidstr(const void *a, const void *b) {
    long la = ((const ItemIdStr *)a)->id, lb = ((const ItemIdStr *)b)->id;
    return (la > lb) - (la < lb);
}

/* Build sorted unique-item array for one seed (union of all users' top-k),
 * keeping the original item id text (all occurrences of the same id carry
 * the same text, so any one of them is a fine representative). */
static ItemIdStr *seed_unique_items(const RecsData *r, int *n_out) {
    int total = r->n_users * r->k;
    ItemIdStr *buf = malloc((size_t)total * sizeof(ItemIdStr));
    for (int i = 0; i < total; i++) {
        buf[i].id = r->items[i];
        memcpy(buf[i].str, r->item_str[i], ITEM_STR_LEN);
    }
    qsort(buf, (size_t)total, sizeof(ItemIdStr), cmp_itemidstr);
    int n = 0;
    for (int i = 0; i < total; i++)
        if (i == 0 || buf[i].id != buf[i - 1].id) buf[n++] = buf[i];
    *n_out = n;
    return buf;
}

/* Count exposures per item across n_seeds sorted unique-item arrays. */
static ItemExposure *count_exposures(ItemIdStr **seed_items, int *seed_n,
                                     int n_seeds, int *n_out) {
    /* Merge-count: pick minimum across cursors. */
    int *cursors = calloc((size_t)n_seeds, sizeof(int));
    int  cap = 4096;
    ItemExposure *exp = malloc((size_t)cap * sizeof(ItemExposure));
    int ne = 0;

    for (;;) {
        /* Find minimum item across all cursors. */
        long minval = LONG_MAX;
        for (int s = 0; s < n_seeds; s++)
            if (cursors[s] < seed_n[s] && seed_items[s][cursors[s]].id < minval)
                minval = seed_items[s][cursors[s]].id;
        if (minval == LONG_MAX) break;

        int count = 0;
        const char *str = NULL;
        for (int s = 0; s < n_seeds; s++)
            if (cursors[s] < seed_n[s] && seed_items[s][cursors[s]].id == minval) {
                if (!str) str = seed_items[s][cursors[s]].str;
                count++;
                cursors[s]++;
            }

        if (ne >= cap) { cap *= 2; exp = realloc(exp, (size_t)cap * sizeof(ItemExposure)); }
        exp[ne].item_id        = minval;
        memcpy(exp[ne].item_str, str, ITEM_STR_LEN);
        exp[ne].exposure_count = count;
        ne++;
    }
    free(cursors);
    *n_out = ne;
    return exp;
}

/* -------------------------------------------------------------------------
 * Statistics: one-sample t-test, Kruskal-Wallis, Spearman
 * ---------------------------------------------------------------------- */

static double ttest_1samp(const double *vals, int n, double mu0, double *p_out) {
    if (n < 2) { *p_out = NAN; return NAN; }
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += vals[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) { double d = vals[i] - mean; var += d * d; }
    var /= (n - 1);
    double se = sqrt(var / n);
    if (se == 0.0) { *p_out = (mean == mu0) ? 1.0 : 0.0; return NAN; }
    double t = (mean - mu0) / se;
    *p_out = 2.0 * t_sf(fabs(t), (double)(n - 1));
    if (*p_out > 1.0) *p_out = 1.0;
    return t;
}

/* Average-rank helper (1-based, tie-averaged). Returns tie correction sum. */
typedef struct { double val; int idx; } VI2;
static int cmp_vi2(const void *a, const void *b) {
    double da = ((const VI2 *)a)->val, db = ((const VI2 *)b)->val;
    return (da > db) - (da < db);
}
static double rank_avg(const double *vals, int n, double *ranks) {
    VI2 *arr = malloc((size_t)n * sizeof(VI2));
    for (int i = 0; i < n; i++) { arr[i].val = vals[i]; arr[i].idx = i; }
    qsort(arr, (size_t)n, sizeof(VI2), cmp_vi2);
    double tc = 0.0;
    int i = 0;
    while (i < n) {
        int j = i;
        while (j + 1 < n && arr[j + 1].val == arr[i].val) j++;
        double avg = ((double)(i + 1) + (double)(j + 1)) / 2.0;
        double t   = (double)(j - i + 1);
        tc += t * t * t - t;
        for (int m = i; m <= j; m++) ranks[arr[m].idx] = avg;
        i = j + 1;
    }
    free(arr);
    return tc;
}

static double kruskal_h(double **groups, const int *sizes, int n_groups,
                         double *p_out) {
    int N = 0;
    for (int i = 0; i < n_groups; i++) N += sizes[i];
    if (N == 0 || n_groups < 2) { *p_out = NAN; return NAN; }

    typedef struct { double val; int grp; } Entry;
    Entry *pool = malloc((size_t)N * sizeof(Entry));
    int idx = 0;
    for (int g = 0; g < n_groups; g++)
        for (int j = 0; j < sizes[g]; j++) {
            pool[idx].val = groups[g][j];
            pool[idx].grp = g;
            idx++;
        }

    /* Sort pool by value for ranking. */
    int cmp_entry(const void *a, const void *b) {
        double da = ((const Entry *)a)->val, db = ((const Entry *)b)->val;
        return (da > db) - (da < db);
    }
    qsort(pool, (size_t)N, sizeof(Entry), cmp_entry);

    double *Ti = calloc((size_t)n_groups, sizeof(double));
    double  tie_sum = 0.0;
    int i2 = 0;
    while (i2 < N) {
        int j = i2;
        while (j + 1 < N && pool[j + 1].val == pool[i2].val) j++;
        double avg = ((double)(i2 + 1) + (double)(j + 1)) / 2.0;
        double t   = (double)(j - i2 + 1);
        tie_sum += t * t * t - t;
        for (int m = i2; m <= j; m++) Ti[pool[m].grp] += avg;
        i2 = j + 1;
    }

    double H = 0.0;
    for (int g = 0; g < n_groups; g++)
        if (sizes[g] > 0) H += Ti[g] * Ti[g] / sizes[g];
    H = 12.0 / ((double)N * (N + 1.0)) * H - 3.0 * (N + 1.0);

    double denom = 1.0 - tie_sum / ((double)N * N * N - N);
    if (denom > 0.0) H /= denom;

    *p_out = chi2_sf(H, (double)(n_groups - 1));
    free(pool);
    free(Ti);
    return H;
}

static double spearman_rho(const double *x, const double *y, int n,
                            double *p_out) {
    if (n < 3) { *p_out = NAN; return NAN; }
    double *rx = malloc((size_t)n * sizeof(double));
    double *ry = malloc((size_t)n * sizeof(double));
    rank_avg(x, n, rx);
    rank_avg(y, n, ry);

    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) { mx += rx[i]; my += ry[i]; }
    mx /= n; my /= n;

    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = rx[i] - mx, dy = ry[i] - my;
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    double rs = (sxx > 0.0 && syy > 0.0) ? sxy / sqrt(sxx * syy) : NAN;

    double dof = (double)(n - 2);
    double radicand = dof / ((rs + 1.0) * (1.0 - rs));
    if (radicand < 0.0) radicand = 0.0;
    double tv = rs * sqrt(radicand);
    double p  = 2.0 * t_sf(fabs(tv), dof);
    if (p > 1.0) p = 1.0;
    *p_out = p;

    free(rx); free(ry);
    return rs;
}

/* -------------------------------------------------------------------------
 * Performance CSV loading
 * ---------------------------------------------------------------------- */

/* Parse header line into metric names (skip user_id). Returns n_metrics. */
static int parse_perf_header(char *line, char names[][64], int max_cols) {
    int n = 0;
    char *tok = strtok(line, ",\r\n");  /* user_id — skip */
    while ((tok = strtok(NULL, ",\r\n")) != NULL && n < max_cols) {
        strncpy(names[n], tok, 63);
        names[n][63] = '\0';
        n++;
    }
    return n;
}

typedef struct { long uid; double vals[MAX_METRICS]; } PerfRow;

static int cmp_perfrow_uid(const void *a, const void *b) {
    long ua = ((const PerfRow *)a)->uid, ub = ((const PerfRow *)b)->uid;
    return (ua > ub) - (ua < ub);
}

/* Load all metrics_*_seed_*.csv (or metrics_val_*_seed_*.csv) for a config.
 * Matches Python's load_perf_metrics: average each metric per user (across
 * every seed and every duplicate row for that user_id -- sequential models
 * emit more than one row per user), THEN take the plain mean of those
 * per-user means across users. This is a two-level mean, not a flat
 * grand-mean over rows -- it only coincides with a flat mean when every
 * user contributes the same row count. Ids are parsed via parse_id() (not
 * bare strtol) since a non-numeric user_id (e.g. Amazon customer-id
 * strings) would otherwise desync the raw pointer-walk field parser. */
static int cmp_str_(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int load_perf_means(const char *config_dir, const char *split,
                            char names[][64], double *means, int max_cols) {
    DIR *d = opendir(config_dir);
    if (!d) return 0;

    const char *prefix  = (strcmp(split, "val") == 0) ? "metrics_val_" : "metrics_";
    const char *exclude = "metrics_val_";

    /* Collect matching filenames and sort them, so seed files are summed
     * in the same order as Python's sorted(config_dir.glob(...)) --
     * floating-point addition isn't associative, and readdir()'s
     * filesystem-dependent order can otherwise flip the last bit or two
     * of a per-config mean, which matters when two configs' means are
     * this close together (this changes their relative rank, and hence
     * downstream Spearman correlations -- see git history for a concrete
     * repro). */
    int fcap = 32, n_files = 0;
    char **fnames = malloc((size_t)fcap * sizeof(char *));
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *fn = ent->d_name;
        if (strncmp(fn, prefix, strlen(prefix)) != 0) continue;
        if (strcmp(split, "test") == 0 && strncmp(fn, exclude, strlen(exclude)) == 0) continue;
        if (!strstr(fn, "_seed_") || !strstr(fn, ".csv")) continue;
        if (n_files >= fcap) { fcap *= 2; fnames = realloc(fnames, (size_t)fcap * sizeof(char *)); }
        fnames[n_files++] = strdup(fn);
    }
    closedir(d);
    qsort(fnames, (size_t)n_files, sizeof(char *), cmp_str_);

    int    n_cols = 0;
    int    header_parsed = 0;
    size_t cap = 4096, n = 0;
    PerfRow *rows = malloc(cap * sizeof(PerfRow));

    for (int fi = 0; fi < n_files; fi++) {
        char fpath[4096];
        snprintf(fpath, sizeof(fpath), "%s/%s", config_dir, fnames[fi]);
        FILE *f = fopen(fpath, "r");
        if (!f) continue;

        char line[4096];
        if (!fgets(line, sizeof(line), f)) { fclose(f); continue; }

        if (!header_parsed) {
            char hdr[4096];
            strncpy(hdr, line, sizeof(hdr) - 1);
            hdr[sizeof(hdr) - 1] = '\0';
            n_cols = parse_perf_header(hdr, names, max_cols);
            header_parsed = 1;
        }

        while (fgets(line, sizeof(line), f)) {
            line[strcspn(line, "\r\n")] = '\0';
            if (!line[0]) continue;
            if (n >= cap) { cap *= 2; rows = realloc(rows, cap * sizeof(PerfRow)); }

            char *save = NULL;
            char *tok = strtok_r(line, ",", &save);
            if (!tok) continue;
            rows[n].uid = parse_id(tok);
            int c = 0;
            for (tok = strtok_r(NULL, ",", &save); tok && c < n_cols; tok = strtok_r(NULL, ",", &save)) {
                rows[n].vals[c++] = strtod(tok, NULL);
            }
            for (; c < n_cols; c++) rows[n].vals[c] = 0.0;
            n++;
        }
        fclose(f);
    }
    for (int fi = 0; fi < n_files; fi++) free(fnames[fi]);
    free(fnames);

    if (n == 0) { free(rows); return 0; }

    qsort(rows, n, sizeof(PerfRow), cmp_perfrow_uid);

    /* First pass: count distinct users and the largest per-user row count,
     * to size buffers for the second pass. */
    int n_users = 0;
    size_t max_cnt = 1;
    {
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j + 1 < n && rows[j + 1].uid == rows[i].uid) j++;
            if (j - i + 1 > max_cnt) max_cnt = j - i + 1;
            n_users++;
            i = j + 1;
        }
    }
    if (n_users == 0) { free(rows); return 0; }

    /* Two-level mean, using the SAME summation algorithms pandas does, not
     * naive `+=`: pandas_groupby_mean for the inner per-user mean (matches
     * `.groupby(level=0).mean()`) and npy_mean (numpy's pairwise/cascade
     * summation) for the outer mean-of-means (matches plain `.mean()` on
     * the resulting Series). Naive summation here produces last-bit
     * differences from pandas that can flip which of two near-tied
     * configs ranks higher -- and Spearman correlation (perf_corr_*.csv)
     * is sensitive to exactly that. */
    double **user_means = malloc((size_t)n_cols * sizeof(double *));
    for (int c = 0; c < n_cols; c++) user_means[c] = malloc((size_t)n_users * sizeof(double));
    double *scratch = malloc(max_cnt * sizeof(double));

    int ui = 0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && rows[j + 1].uid == rows[i].uid) j++;
        int cnt = (int)(j - i + 1);
        for (int c = 0; c < n_cols; c++) {
            for (size_t r = i; r <= j; r++) scratch[r - i] = rows[r].vals[c];
            user_means[c][ui] = pandas_groupby_mean(scratch, cnt);
        }
        ui++;
        i = j + 1;
    }
    free(scratch);
    free(rows);

    for (int c = 0; c < n_cols; c++) {
        means[c] = npy_mean(user_means[c], n_users);
        free(user_means[c]);
    }
    free(user_means);
    return n_cols;
}

/* -------------------------------------------------------------------------
 * Seed-file discovery
 * ---------------------------------------------------------------------- */

typedef struct { int seed; char path[4096]; } SeedFile;
static int cmp_sf(const void *a, const void *b) {
    return ((const SeedFile *)a)->seed - ((const SeedFile *)b)->seed;
}

static int find_seed_files(const char *config_dir, const char *split,
                            SeedFile *out, int max_seeds) {
    DIR *d = opendir(config_dir);
    if (!d) return 0;

    const char *prefix  = (strcmp(split, "val") == 0) ? "recs_val_" : "recs_";
    const char *exclude = "recs_val_";
    int n = 0;

    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && n < max_seeds) {
        const char *fn = ent->d_name;
        if (strncmp(fn, prefix, strlen(prefix)) != 0) continue;
        if (strcmp(split, "test") == 0 && strncmp(fn, exclude, strlen(exclude)) == 0) continue;
        /* Find _seed_ token before .csv */
        const char *sp = strstr(fn, "_seed_");
        if (!sp) continue;
        const char *cp = strstr(fn, ".csv");
        if (!cp || cp < sp) continue;

        int seed = atoi(sp + 6);
        snprintf(out[n].path, sizeof(out[n].path), "%s/%s", config_dir, fn);
        out[n].seed = seed;
        n++;
    }
    closedir(d);
    qsort(out, (size_t)n, sizeof(SeedFile), cmp_sf);
    return n;
}

/* -------------------------------------------------------------------------
 * Per-config analysis
 * ---------------------------------------------------------------------- */

void analyze_config_split(const char *group_dir, const char *config_name,
                           const char *split, int k, ConfigResult *res) {
    memset(res, 0, sizeof(*res));
    strncpy(res->name, config_name, sizeof(res->name) - 1);
    res->valid = 0;

    char config_dir[4096];
    snprintf(config_dir, sizeof(config_dir), "%s/%s", group_dir, config_name);

    SeedFile sfiles[MAX_SEEDS];
    int n_seeds = find_seed_files(config_dir, split, sfiles, MAX_SEEDS);
    if (n_seeds < 2) return;

    /* Load all seed recs. */
    RecsData *rdata[MAX_SEEDS];
    int n_loaded = 0;
    for (int s = 0; s < n_seeds; s++) {
        rdata[n_loaded] = recs_load(sfiles[s].path, sfiles[s].seed);
        if (rdata[n_loaded]) n_loaded++;
    }
    if (n_loaded < 2) {
        for (int s = 0; s < n_loaded; s++) recs_free(rdata[s]);
        return;
    }

    int eff_k = (k < rdata[0]->k) ? k : rdata[0]->k;

    /* Compute pairwise metrics. */
    int n_pairs = n_loaded * (n_loaded - 1) / 2;
    PairResult *pairs = malloc((size_t)n_pairs * sizeof(PairResult));
    int pi = 0;

    for (int sa = 0; sa < n_loaded; sa++) {
        for (int sb = sa + 1; sb < n_loaded; sb++) {
            const RecsData *ra = rdata[sa], *rb = rdata[sb];
            /* Find common users (merge two sorted uid arrays). */
            double jacc_sum = 0.0, ao_sum = 0.0;
            int n_common = 0;
            int ia = 0, ib = 0;
            while (ia < ra->n_users && ib < rb->n_users) {
                if (ra->uid[ia] == rb->uid[ib]) {
                    const long *items_a = &ra->items[(size_t)ia * ra->k];
                    const long *items_b = &rb->items[(size_t)ib * rb->k];
                    jacc_sum += jaccard_at_k(items_a, items_b, eff_k);
                    ao_sum   += average_overlap(items_a, items_b, eff_k);
                    n_common++;
                    ia++; ib++;
                } else if (ra->uid[ia] < rb->uid[ib]) {
                    ia++;
                } else {
                    ib++;
                }
            }
            pairs[pi].seed_a      = rdata[sa]->seed;
            pairs[pi].seed_b      = rdata[sb]->seed;
            pairs[pi].n_users     = n_common;
            pairs[pi].mean_jaccard = (n_common > 0) ? jacc_sum / n_common : 0.0;
            pairs[pi].mean_ao      = (n_common > 0) ? ao_sum   / n_common : 0.0;
            pi++;
        }
    }

    /* Item exposure per seed → count across seeds. */
    ItemIdStr **seed_items = malloc((size_t)n_loaded * sizeof(ItemIdStr *));
    int        *seed_n     = malloc((size_t)n_loaded * sizeof(int));
    for (int s = 0; s < n_loaded; s++)
        seed_items[s] = seed_unique_items(rdata[s], &seed_n[s]);

    int n_exp;
    ItemExposure *exp = count_exposures(seed_items, seed_n, n_loaded, &n_exp);
    for (int s = 0; s < n_loaded; s++) free(seed_items[s]);
    free(seed_items);
    free(seed_n);

    /* Item stability summary. */
    int n_always = 0, n_unstable = 0;
    double rate_sum = 0.0;
    for (int i = 0; i < n_exp; i++) {
        if (exp[i].exposure_count == n_loaded) n_always++;
        else {
            n_unstable++;
            rate_sum += (double)exp[i].exposure_count / n_loaded;
        }
    }

    /* Summary stats across pairs. */
    double jm = 0.0, am = 0.0, j2 = 0.0, a2 = 0.0;
    double jmin = 1e300, jmax = -1e300, amin = 1e300, amax = -1e300;
    for (int p = 0; p < n_pairs; p++) {
        double jv = pairs[p].mean_jaccard, av = pairs[p].mean_ao;
        jm += jv; am += av;
        j2 += jv * jv; a2 += av * av;
        if (jv < jmin) jmin = jv;
        if (jv > jmax) jmax = jv;
        if (av < amin) amin = av;
        if (av > amax) amax = av;
    }
    if (n_pairs > 0) {
        jm /= n_pairs; am /= n_pairs;
        double jvar = (j2 / n_pairs) - jm * jm;
        double avar = (a2 / n_pairs) - am * am;
        res->jacc_std = (n_pairs > 1) ? sqrt((j2 - n_pairs * jm * jm) / (n_pairs - 1)) : 0.0;
        res->ao_std   = (n_pairs > 1) ? sqrt((a2 - n_pairs * am * am) / (n_pairs - 1)) : 0.0;
        (void)jvar; (void)avar;
    }
    res->jacc_mean = jm; res->ao_mean = am;
    res->jacc_min  = jmin; res->jacc_max = jmax;
    res->ao_min    = amin; res->ao_max   = amax;

    /* Performance means. */
    char  pnames[MAX_METRICS][64];
    double pmeans[MAX_METRICS];
    int n_perf = load_perf_means(config_dir, split, pnames, pmeans, MAX_METRICS);
    res->n_perf = n_perf;
    for (int c = 0; c < n_perf; c++) {
        strncpy(res->perf_names[c], pnames[c], 63);
        res->perf_means[c] = pmeans[c];
    }

    /* Store results. */
    res->pairs   = pairs;
    res->n_pairs = n_pairs;
    res->n_seeds = n_loaded;
    /* Store the raw requested k (not eff_k): Python's random_baseline() uses
     * the CLI k verbatim, unconditionally -- jaccard_at_k/average_overlap
     * there just slice a[:k] (a no-op if the list is shorter), it never
     * reduces k itself the way eff_k does here. */
    res->k       = k;
    res->items   = exp;
    res->n_items = n_exp;
    res->n_items_seen = n_exp;
    res->pct_always   = (n_exp > 0) ? 100.0 * n_always  / n_exp : 0.0;
    res->pct_unstable = (n_exp > 0) ? 100.0 * n_unstable / n_exp : 0.0;
    res->mean_exposure_rate_unstable = (n_unstable > 0) ? rate_sum / n_unstable : NAN;
    res->valid = 1;

    for (int s = 0; s < n_loaded; s++) recs_free(rdata[s]);
}

/* -------------------------------------------------------------------------
 * CSV output
 * ---------------------------------------------------------------------- */

/* Write pairwise_{split}.csv */
static void write_pairwise(ConfigResult *results, int n_configs,
                            const char *out_dir, const char *split) {
    char fname[64];
    snprintf(fname, sizeof(fname), "pairwise_%s.csv", split);
    FILE *f = open_out(out_dir, fname);
    if (!f) return;
    fprintf(f, "config,seed_a,seed_b,n_users,mean_jaccard,mean_ao\n");
    for (int ci = 0; ci < n_configs; ci++) {
        const ConfigResult *r = &results[ci];
        if (!r->valid) continue;
        for (int p = 0; p < r->n_pairs; p++) {
            fprintf(f, "%s,%d,%d,%d,%.17g,%.17g\n",
                    r->name,
                    r->pairs[p].seed_a, r->pairs[p].seed_b,
                    r->pairs[p].n_users,
                    r->pairs[p].mean_jaccard,
                    r->pairs[p].mean_ao);
        }
    }
    fclose(f);
}

/* Write summary_{split}.csv */
static void write_summary(ConfigResult *results, int n_configs,
                           const char *out_dir, const char *split) {
    char fname[64];
    snprintf(fname, sizeof(fname), "summary_%s.csv", split);
    FILE *f = open_out(out_dir, fname);
    if (!f) return;
    fprintf(f, "config,mean_jaccard_mean,mean_jaccard_std,mean_jaccard_min,"
               "mean_jaccard_max,mean_ao_mean,mean_ao_std,mean_ao_min,mean_ao_max,"
               "n_items_seen,pct_always,pct_unstable,mean_exposure_rate_unstable\n");
    for (int ci = 0; ci < n_configs; ci++) {
        const ConfigResult *r = &results[ci];
        if (!r->valid) continue;
        fprintf(f, "%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
                   "%d,%.17g,%.17g,%.17g\n",
                r->name,
                r->jacc_mean, r->jacc_std, r->jacc_min, r->jacc_max,
                r->ao_mean,   r->ao_std,   r->ao_min,   r->ao_max,
                r->n_items_seen,
                r->pct_always, r->pct_unstable,
                r->mean_exposure_rate_unstable);
    }
    fclose(f);
}

static int cmp_itemexposure_str(const void *a, const void *b) {
    return strcmp(((const ItemExposure *)a)->item_str, ((const ItemExposure *)b)->item_str);
}

/* Write item_stability_{split}.csv */
static void write_item_stability(ConfigResult *results, int n_configs,
                                  const char *out_dir, const char *split) {
    char fname[64];
    snprintf(fname, sizeof(fname), "item_stability_%s.csv", split);
    FILE *f = open_out(out_dir, fname);
    if (!f) return;
    fprintf(f, "config,item_id,exposure_count,n_seeds,exposure_rate\n");
    for (int ci = 0; ci < n_configs; ci++) {
        const ConfigResult *r = &results[ci];
        if (!r->valid) continue;

        /* Python's item_counts dict is keyed by the raw item id STRING, and
         * rows are written in sorted(item_counts.items()) order -- i.e.
         * lexicographic string order, not numeric. Sort a copy here so
         * output matches (r->items itself stays id-sorted for the O(log n)
         * lookups elsewhere). */
        ItemExposure *sorted = malloc((size_t)r->n_items * sizeof(ItemExposure));
        memcpy(sorted, r->items, (size_t)r->n_items * sizeof(ItemExposure));
        qsort(sorted, (size_t)r->n_items, sizeof(ItemExposure), cmp_itemexposure_str);

        for (int i = 0; i < r->n_items; i++) {
            fprintf(f, "%s,%s,%d,%d,%.17g\n",
                    r->name,
                    sorted[i].item_str,
                    sorted[i].exposure_count,
                    r->n_seeds,
                    (double)sorted[i].exposure_count / r->n_seeds);
        }
        free(sorted);
    }
    fclose(f);
}

/* Write config_stats_{split}.csv and global_stats_{split}.csv */
static void write_stats(ConfigResult *results, int n_configs,
                         const char *out_dir, const char *split) {
    /* config_stats */
    {
        char fname[64];
        snprintf(fname, sizeof(fname), "config_stats_%s.csv", split);
        FILE *f = open_out(out_dir, fname);
        if (!f) return;
        fprintf(f, "config,n_pairs,random_jaccard_baseline,observed_jaccard_mean,"
                   "jaccard_delta,jaccard_t,jaccard_p,"
                   "random_ao_baseline,observed_ao_mean,ao_delta,ao_t,ao_p\n");

        /* Random baseline: matches analyze_group() in sim_analysis.py, which
         * computes ONE n_items estimate per (group, split) -- the max
         * n_items_seen across ALL configs -- and applies the resulting
         * baseline to every config's row, rather than a baseline that
         * varies per config's own (smaller) n_items_seen. */
        int k = 10;
        int n_items_seen_any = 0;
        for (int ci = 0; ci < n_configs; ci++) {
            if (!results[ci].valid) continue;
            k = results[ci].k;
            if (results[ci].n_items_seen > n_items_seen_any) n_items_seen_any = results[ci].n_items_seen;
        }
        int N = (n_items_seen_any > k) ? n_items_seen_any : k + 1;
        double ej = (double)k / (2.0 * N - k);
        double ea = (double)(k + 1) / (2.0 * N);

        for (int ci = 0; ci < n_configs; ci++) {
            const ConfigResult *r = &results[ci];
            if (!r->valid) continue;

            double jacc_vals[MAX_PAIRS], ao_vals[MAX_PAIRS];
            for (int p = 0; p < r->n_pairs; p++) {
                jacc_vals[p] = r->pairs[p].mean_jaccard;
                ao_vals[p]   = r->pairs[p].mean_ao;
            }

            double pj, pa, tj, ta;
            tj = ttest_1samp(jacc_vals, r->n_pairs, ej, &pj);
            ta = ttest_1samp(ao_vals,   r->n_pairs, ea, &pa);

            double jmean = r->jacc_mean, amean = r->ao_mean;
            fprintf(f, "%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,"
                       "%.17g,%.17g,%.17g,%.17g,%.17g\n",
                    r->name, r->n_pairs,
                    ej, jmean, jmean - ej, tj, pj,
                    ea, amean, amean - ea, ta, pa);
        }
        fclose(f);
    }

    /* global_stats */
    {
        char fname[64];
        snprintf(fname, sizeof(fname), "global_stats_%s.csv", split);
        FILE *f = open_out(out_dir, fname);
        if (!f) return;
        fprintf(f, "n_configs,jaccard_H,jaccard_p,ao_H,ao_p\n");

        /* Collect per-config pairwise arrays for KW. */
        double *jgroups[MAX_CONFIGS], *agroups[MAX_CONFIGS];
        int     gsizes[MAX_CONFIGS];
        int     ng = 0;
        memset(gsizes, 0, sizeof(gsizes));
        for (int ci = 0; ci < n_configs; ci++) {
            const ConfigResult *r = &results[ci];
            if (!r->valid || r->n_pairs == 0) continue;
            jgroups[ng] = malloc((size_t)r->n_pairs * sizeof(double));
            agroups[ng] = malloc((size_t)r->n_pairs * sizeof(double));
            for (int p = 0; p < r->n_pairs; p++) {
                jgroups[ng][p] = r->pairs[p].mean_jaccard;
                agroups[ng][p] = r->pairs[p].mean_ao;
            }
            gsizes[ng] = r->n_pairs;
            ng++;
        }

        double pj, pa, hj, ha;
        hj = kruskal_h(jgroups, gsizes, ng, &pj);
        ha = kruskal_h(agroups, gsizes, ng, &pa);
        fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g\n", ng, hj, pj, ha, pa);

        for (int i = 0; i < ng; i++) { free(jgroups[i]); free(agroups[i]); }
        fclose(f);
    }
}

/* Write perf_corr_{split}.csv */
static void write_perf_corr(ConfigResult *results, int n_configs,
                              const char *out_dir, const char *split) {
    /* Collect configs with both agreement and perf data. */
    double jacc_arr[MAX_CONFIGS], ao_arr[MAX_CONFIGS];
    double perf_arrs[MAX_METRICS][MAX_CONFIGS];
    char   pnames[MAX_METRICS][64];
    int    n_perf_cols = 0;
    int    n_valid = 0;

    for (int ci = 0; ci < n_configs; ci++) {
        const ConfigResult *r = &results[ci];
        if (!r->valid || r->n_perf == 0) continue;
        if (n_valid == 0) {
            n_perf_cols = r->n_perf;
            for (int c = 0; c < n_perf_cols; c++)
                strncpy(pnames[c], r->perf_names[c], 63);
        }
        jacc_arr[n_valid] = r->jacc_mean;
        ao_arr[n_valid]   = r->ao_mean;
        for (int c = 0; c < n_perf_cols && c < r->n_perf; c++)
            perf_arrs[c][n_valid] = r->perf_means[c];
        n_valid++;
    }

    if (n_valid < 3) return;

    char fname[64];
    snprintf(fname, sizeof(fname), "perf_corr_%s.csv", split);
    FILE *f = open_out(out_dir, fname);
    if (!f) return;
    fprintf(f, "metric,jaccard_rho,jaccard_p,ao_rho,ao_p,n_configs\n");

    for (int c = 0; c < n_perf_cols; c++) {
        double pj, pa, rj, ra;
        rj = spearman_rho(jacc_arr, perf_arrs[c], n_valid, &pj);
        ra = spearman_rho(ao_arr,   perf_arrs[c], n_valid, &pa);
        fprintf(f, "%s,%.17g,%.17g,%.17g,%.17g,%d\n",
                pnames[c], rj, pj, ra, pa, n_valid);
    }
    fclose(f);
}

void write_split_csvs(ConfigResult *results, int n_configs,
                       const char *out_dir, const char *group,
                       const char *split) {
    char dir[4096];
    snprintf(dir, sizeof(dir), "%s/%s", out_dir, group);
    mkdir_p(dir);

    write_pairwise(results, n_configs, dir, split);
    write_summary(results, n_configs, dir, split);
    write_item_stability(results, n_configs, dir, split);
    write_stats(results, n_configs, dir, split);
    write_perf_corr(results, n_configs, dir, split);
}
