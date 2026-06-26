#ifndef RECSIO_H
#define RECSIO_H

#define MAX_K 64

/* One seed's top-k recommendation lists, sorted by user_id. */
typedef struct {
    int   seed;
    long *uid;    /* n_users entries, sorted ascending */
    long *items;  /* items[i*k .. i*k+k-1] for user i */
    int   n_users;
    int   k;
} RecsData;

/* Load a recs_*.csv file.  Returns NULL on failure. */
RecsData *recs_load(const char *path, int seed);

void recs_free(RecsData *r);

#endif
