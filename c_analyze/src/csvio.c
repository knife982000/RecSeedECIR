#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "csvio.h"
#include "specialfunc.h"

#define INITIAL_CAP 1024

long parse_id(const char *s) {
    size_t len = strlen(s);
    if (len > 0) {
        size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
        int all_digit = (i < len);
        for (size_t j = i; j < len; j++) {
            if (s[j] < '0' || s[j] > '9') { all_digit = 0; break; }
        }
        if (all_digit) {
            char *end;
            long v = strtol(s, &end, 10);
            if ((size_t)(end - s) == len) return v;
        }
    }
    /* FNV-1a 64-bit hash for non-numeric ids. */
    unsigned long h = 1469598103934665603UL;
    for (size_t j = 0; j < len; j++) {
        h ^= (unsigned char)s[j];
        h *= 1099511628211UL;
    }
    return (long)h;
}

UidRun *csv_table_build_uid_runs(const CsvTable *t, int *n_out) {
    UidRun *runs = malloc((size_t)(t->n_rows > 0 ? t->n_rows : 1) * sizeof(UidRun));
    int n = 0, i = 0;
    while (i < t->n_rows) {
        int j = i;
        while (j + 1 < t->n_rows && t->uid[j + 1] == t->uid[i]) j++;
        runs[n].uid = t->uid[i];
        runs[n].start = i;
        runs[n].len = j - i + 1;
        n++;
        i = j + 1;
    }
    *n_out = n;
    return runs;
}

int uid_run_find(const UidRun *runs, int n, long uid) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (runs[mid].uid == uid) return mid;
        if (runs[mid].uid < uid) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

typedef struct {
    long uid;
    double *vals;
    int orig_idx;
} RawRow;

static int cmp_raw_row(const void *a, const void *b) {
    long ua = ((const RawRow *)a)->uid, ub = ((const RawRow *)b)->uid;
    return (ua > ub) - (ua < ub);
}

static int cmp_long(const void *a, const void *b) {
    long la = *(const long *)a, lb = *(const long *)b;
    return (la > lb) - (la < lb);
}

static char **split_line(char *line, int *n_tokens_out) {
    int cap = 16, n = 0;
    char **tokens = malloc((size_t)cap * sizeof(char *));
    char *save = NULL;
    char *tok = strtok_r(line, ",\n\r", &save);
    while (tok) {
        if (n >= cap) { cap *= 2; tokens = realloc(tokens, (size_t)cap * sizeof(char *)); }
        tokens[n++] = tok;
        tok = strtok_r(NULL, ",\n\r", &save);
    }
    *n_tokens_out = n;
    return tokens;
}

/* Computes each column's mean in file order (file_rank[k] = sorted index of
 * the k-th file row) and returns a newly allocated array of length n_cols. */
static double *compute_col_means_file_order(double **col, const int *file_rank,
                                              int n_rows, int n_cols) {
    double *means = malloc((size_t)n_cols * sizeof(double));
    double *tmp = malloc((size_t)n_rows * sizeof(double));
    for (int c = 0; c < n_cols; c++) {
        for (int k = 0; k < n_rows; k++) tmp[k] = col[c][file_rank[k]];
        means[c] = npy_mean(tmp, n_rows);
    }
    free(tmp);
    return means;
}

CsvTable *csv_table_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;

    char *line = NULL;
    size_t linecap = 0;
    if (getline(&line, &linecap, f) < 0) { fclose(f); free(line); return NULL; }

    int n_header_tokens;
    char **header_tokens = split_line(line, &n_header_tokens);
    if (n_header_tokens < 2) { fclose(f); free(line); free(header_tokens); return NULL; }

    int n_cols = n_header_tokens - 1;
    char **col_names = malloc((size_t)n_cols * sizeof(char *));
    for (int c = 0; c < n_cols; c++) col_names[c] = strdup(header_tokens[c + 1]);
    free(header_tokens);

    int cap = INITIAL_CAP, n_rows = 0;
    RawRow *rows = malloc((size_t)cap * sizeof(RawRow));

    ssize_t nread;
    while ((nread = getline(&line, &linecap, f)) >= 0) {
        if (nread <= 1) continue;  /* skip blank trailing lines */
        int n_tokens;
        char **tokens = split_line(line, &n_tokens);
        if (n_tokens < n_cols + 1) { free(tokens); continue; }

        if (n_rows >= cap) { cap *= 2; rows = realloc(rows, (size_t)cap * sizeof(RawRow)); }
        rows[n_rows].uid = parse_id(tokens[0]);
        rows[n_rows].vals = malloc((size_t)n_cols * sizeof(double));
        for (int c = 0; c < n_cols; c++) rows[n_rows].vals[c] = strtod(tokens[c + 1], NULL);
        rows[n_rows].orig_idx = n_rows;
        n_rows++;
        free(tokens);
    }
    free(line);
    fclose(f);

    qsort(rows, (size_t)n_rows, sizeof(RawRow), cmp_raw_row);

    CsvTable *t = malloc(sizeof(CsvTable));
    t->n_rows = n_rows;
    t->n_cols = n_cols;
    t->col_names = col_names;
    t->uid = malloc((size_t)n_rows * sizeof(long));
    t->col = malloc((size_t)n_cols * sizeof(double *));
    t->file_rank = malloc((size_t)n_rows * sizeof(int));
    for (int c = 0; c < n_cols; c++) t->col[c] = malloc((size_t)n_rows * sizeof(double));

    for (int p = 0; p < n_rows; p++) {
        t->uid[p] = rows[p].uid;
        for (int c = 0; c < n_cols; c++) t->col[c][p] = rows[p].vals[c];
        t->file_rank[rows[p].orig_idx] = p;
        free(rows[p].vals);
    }
    free(rows);

    t->col_mean = compute_col_means_file_order(t->col, t->file_rank, t->n_rows, t->n_cols);
    return t;
}

void csv_table_free(CsvTable *t) {
    if (!t) return;
    for (int c = 0; c < t->n_cols; c++) { free(t->col[c]); free(t->col_names[c]); }
    free(t->col);
    free(t->col_names);
    free(t->col_mean);
    free(t->file_rank);
    free(t->uid);
    free(t);
}

int csv_table_find_col(const CsvTable *t, const char *name) {
    for (int c = 0; c < t->n_cols; c++) {
        if (strcmp(t->col_names[c], name) == 0) return c;
    }
    return -1;
}

CsvTable *csv_table_filter_users(const CsvTable *t, const long *keep, int n_keep) {
    long *sorted_keep = malloc((size_t)n_keep * sizeof(long));
    memcpy(sorted_keep, keep, (size_t)n_keep * sizeof(long));
    qsort(sorted_keep, (size_t)n_keep, sizeof(long), cmp_long);

    int *mask = calloc((size_t)t->n_rows, sizeof(int));
    int *old_to_new = malloc((size_t)t->n_rows * sizeof(int));
    int n_match = 0;
    {
        /* t->uid may contain duplicates (sequential models emit more than
         * one row per user_id); since it's sorted, duplicates of the same
         * uid are contiguous, so `j` must NOT advance past a matched
         * `sorted_keep[j]` until `i` has moved on to a strictly greater
         * uid -- otherwise only the first of each duplicate run gets kept,
         * silently dropping the rest (unlike pandas' boolean-mask
         * filtering, which keeps every matching row). */
        int i = 0, j = 0;
        while (i < t->n_rows && j < n_keep) {
            if (t->uid[i] == sorted_keep[j]) { mask[i] = 1; old_to_new[i] = n_match; n_match++; i++; }
            else if (t->uid[i] < sorted_keep[j]) i++;
            else j++;
        }
    }
    free(sorted_keep);

    CsvTable *out = malloc(sizeof(CsvTable));
    out->n_rows = n_match;
    out->n_cols = t->n_cols;
    out->col_names = malloc((size_t)t->n_cols * sizeof(char *));
    for (int c = 0; c < t->n_cols; c++) out->col_names[c] = strdup(t->col_names[c]);
    out->uid = malloc((size_t)n_match * sizeof(long));
    out->col = malloc((size_t)t->n_cols * sizeof(double *));
    out->file_rank = malloc((size_t)n_match * sizeof(int));
    for (int c = 0; c < t->n_cols; c++) out->col[c] = malloc((size_t)n_match * sizeof(double));

    int k = 0;
    for (int r = 0; r < t->n_rows; r++) {
        if (!mask[r]) continue;
        out->uid[k] = t->uid[r];
        for (int c = 0; c < t->n_cols; c++) out->col[c][k] = t->col[c][r];
        k++;
    }

    /* Rebuild file_rank for the subset: replay the original file_rank
     * (which lists sorted indices in file order) keeping only matched rows,
     * remapped to their new sorted positions -- this preserves pandas'
     * order-preserving boolean-mask filtering semantics (df[mask]). */
    int m = 0;
    for (int kk = 0; kk < t->n_rows; kk++) {
        int old_sorted_idx = t->file_rank[kk];
        if (mask[old_sorted_idx]) out->file_rank[m++] = old_to_new[old_sorted_idx];
    }

    free(mask);
    free(old_to_new);

    out->col_mean = compute_col_means_file_order(out->col, out->file_rank, out->n_rows, out->n_cols);
    return out;
}
