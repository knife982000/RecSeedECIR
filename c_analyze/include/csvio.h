#ifndef CSVIO_H
#define CSVIO_H

#include <stddef.h>

/* Parses a raw CSV/JSON identifier token into a stable long: if the token
 * is a pure base-10 integer it is parsed as such (bit-for-bit identical to
 * plain strtol for numeric-id datasets like ml-1m); otherwise (e.g. Amazon
 * customer-id / ASIN strings, which start with a letter) it is hashed with
 * FNV-1a into a 64-bit value instead of silently collapsing to 0. The
 * result is only ever used for equality/ordering (grouping, set
 * intersection) -- ids are never printed back out from this value. */
long parse_id(const char *s);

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

/* One contiguous run of equal-uid rows in a uid-sorted CsvTable (or any
 * other uid-sorted long array): rows [start, start+len) all share `uid`.
 * Used to handle datasets where a user_id appears more than once per file
 * (e.g. sequential models emitting multiple evaluation windows per user). */
typedef struct { long uid; int start; int len; } UidRun;

/* Groups `t`'s rows (which are sorted ascending by uid) into contiguous
 * per-uid runs. Returns a newly allocated array of length *n_out, sorted
 * ascending by uid (caller frees). */
UidRun *csv_table_build_uid_runs(const CsvTable *t, int *n_out);

/* Binary search for `uid` in a UidRun array sorted ascending by uid.
 * Returns the index into `runs`, or -1 if not found. */
int uid_run_find(const UidRun *runs, int n, long uid);

#endif
