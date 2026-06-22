#ifndef CSVIO_H
#define CSVIO_H

/* A loaded metrics_*.csv / metrics_val_*.csv table: rows sorted ascending
 * by user id, values stored column-major (one array per metric column). */
typedef struct {
    long *uid;          /* length n_rows, sorted ascending */
    double **col;       /* col[c][i]: metric c, row i (sorted-by-uid order) */
    char **col_names;   /* length n_cols */
    double *col_mean;   /* length n_cols; mean computed in original file row
                          * order (matches pandas .mean() bit-for-bit, which
                          * pairwise-sums in file order, not uid-sorted order) */
    int *file_rank;     /* length n_rows; file_rank[k] = sorted-array index of
                          * the k-th row in original file order, so that
                          * col[c][file_rank[k]] for k=0..n_rows-1 replays the
                          * column in file order. Needed because boolean-mask
                          * filtering in pandas (df[mask]) preserves file row
                          * order, not uid order. */
    int n_rows;
    int n_cols;
} CsvTable;

/* Loads a CSV with header "user_id,<metric1>,<metric2>,...". Returns NULL
 * on failure (missing file, malformed header). */
CsvTable *csv_table_load(const char *path);

void csv_table_free(CsvTable *t);

/* Index of a metric column by name, or -1 if absent. */
int csv_table_find_col(const CsvTable *t, const char *name);

/* Restrict `t` to rows whose uid is in the sorted array `keep` (length
 * n_keep). Returns a newly allocated CsvTable (caller frees). */
CsvTable *csv_table_filter_users(const CsvTable *t, const long *keep, int n_keep);

#endif
