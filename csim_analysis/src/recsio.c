#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "recsio.h"
#include "util.h"

typedef struct { long uid; long items[MAX_K]; char item_str[MAX_K][ITEM_STR_LEN]; int orig_idx; } RecsRow;

/* Sort by uid ascending, then by original file order ascending, so that
 * within a uid group the LAST element is the one that appeared last in
 * the file. */
static int cmp_row_uid_then_orig(const void *a, const void *b) {
    const RecsRow *ra = a, *rb = b;
    if (ra->uid != rb->uid) return (ra->uid > rb->uid) - (ra->uid < rb->uid);
    return (ra->orig_idx > rb->orig_idx) - (ra->orig_idx < rb->orig_idx);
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

        char *save = NULL;
        char *tok = strtok_r(line, ",", &save);
        if (!tok) continue;
        rows[n].uid = parse_id(tok);
        int i = 0;
        for (tok = strtok_r(NULL, ",", &save); tok && i < k; tok = strtok_r(NULL, ",", &save)) {
            rows[n].items[i] = parse_id(tok);
            strncpy(rows[n].item_str[i], tok, ITEM_STR_LEN - 1);
            rows[n].item_str[i][ITEM_STR_LEN - 1] = '\0';
            i++;
        }
        for (; i < k; i++) { rows[n].items[i] = 0; rows[n].item_str[i][0] = '\0'; }
        rows[n].orig_idx = n;
        n++;
    }
    fclose(f);

    /* Keep only the LAST occurrence of each user_id -- matches Python's
     * sim_analysis.py:load_recs, which builds a dict via `result[uid] =
     * items`: later rows silently overwrite earlier ones for the same
     * user_id. This matters for sequential models (BERT4Rec/SASRec) that
     * emit one row per evaluation window rather than one row per user. */
    qsort(rows, (size_t)n, sizeof(RecsRow), cmp_row_uid_then_orig);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (i + 1 < n && rows[i + 1].uid == rows[i].uid) continue;  /* not the last of its group */
        rows[m++] = rows[i];
    }
    n = m;  /* rows[0..n) is now unique-uid and still uid-ascending */

    RecsData *r = malloc(sizeof(RecsData));
    r->seed    = seed;
    r->n_users = n;
    r->k       = k;
    r->uid      = malloc((size_t)n * sizeof(long));
    r->items    = malloc((size_t)n * (size_t)k * sizeof(long));
    r->item_str = malloc((size_t)n * (size_t)k * sizeof(*r->item_str));
    for (int i = 0; i < n; i++) {
        r->uid[i] = rows[i].uid;
        memcpy(&r->items[(size_t)i * (size_t)k], rows[i].items,
               (size_t)k * sizeof(long));
        memcpy(&r->item_str[(size_t)i * (size_t)k], rows[i].item_str,
               (size_t)k * sizeof(*r->item_str));
    }
    free(rows);
    return r;
}

void recs_free(RecsData *r) {
    if (!r) return;
    free(r->uid);
    free(r->items);
    free(r->item_str);
    free(r);
}
