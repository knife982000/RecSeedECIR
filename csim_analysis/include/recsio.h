#ifndef RECSIO_H
#define RECSIO_H

#define MAX_K 64
#define ITEM_STR_LEN 32  /* longest real item id seen (ASINs) is ~10 chars */

/* One seed's top-k recommendation lists, sorted by user_id. */
typedef struct {
    int   seed;
    long *uid;    /* n_users entries, sorted ascending */
    long *items;  /* items[i*k .. i*k+k-1] for user i -- parse_id()'d, used
                   * for equality/matching only */
    char (*item_str)[ITEM_STR_LEN];  /* same shape as items: the original
                                       * (possibly non-numeric) item id text,
                                       * kept so output CSVs can print the
                                       * real id instead of its long value */
    int   n_users;
    int   k;
} RecsData;

/* Load a recs_*.csv file.  Returns NULL on failure. */
RecsData *recs_load(const char *path, int seed);

void recs_free(RecsData *r);

#endif
