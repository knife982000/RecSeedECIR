#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "recsio.h"

typedef struct { long uid; long items[MAX_K]; } RecsRow;

static int cmp_row(const void *a, const void *b) {
    long la = ((const RecsRow *)a)->uid, lb = ((const RecsRow *)b)->uid;
    return (la > lb) - (la < lb);
}

RecsData *recs_load(const char *path, int seed) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;

    char line[8192];

    /* Read header to count item columns (number of commas). */
    if (!fgets(line, sizeof(line), f)) { fclose(f); return NULL; }
    int k = 0;
    for (char *p = line; *p; p++) if (*p == ',') k++;
    if (k <= 0 || k > MAX_K) { fclose(f); return NULL; }

    size_t cap = 2048;
    RecsRow *rows = malloc(cap * sizeof(RecsRow));
    if (!rows) { fclose(f); return NULL; }
    int n = 0;

    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;

        if (n >= (int)cap) {
            cap *= 2;
            rows = realloc(rows, cap * sizeof(RecsRow));
        }

        char *p = line, *end;
        rows[n].uid = strtol(p, &end, 10);
        p = end;
        for (int i = 0; i < k; i++) {
            if (*p == ',') p++;
            rows[n].items[i] = strtol(p, &end, 10);
            p = end;
        }
        n++;
    }
    fclose(f);

    qsort(rows, (size_t)n, sizeof(RecsRow), cmp_row);

    RecsData *r = malloc(sizeof(RecsData));
    r->seed    = seed;
    r->n_users = n;
    r->k       = k;
    r->uid     = malloc((size_t)n * sizeof(long));
    r->items   = malloc((size_t)n * (size_t)k * sizeof(long));
    for (int i = 0; i < n; i++) {
        r->uid[i] = rows[i].uid;
        memcpy(&r->items[(size_t)i * (size_t)k], rows[i].items,
               (size_t)k * sizeof(long));
    }
    free(rows);
    return r;
}

void recs_free(RecsData *r) {
    if (!r) return;
    free(r->uid);
    free(r->items);
    free(r);
}
