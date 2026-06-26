#include <stdlib.h>
#include <pthread.h>
#include <unistd.h>
#include "threadpool.h"

typedef struct {
    int start, end, thread_id;
    ParallelForFn fn;
    void *ctx;
} Chunk;

static void *run_chunk(void *arg) {
    Chunk *c = (Chunk *)arg;
    c->fn(c->start, c->end, c->thread_id, c->ctx);
    return NULL;
}

void parallel_for(int n, int n_threads, ParallelForFn fn, void *ctx) {
    if (n <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n) n_threads = n;

    if (n_threads == 1) {
        fn(0, n, 0, ctx);
        return;
    }

    pthread_t *tids = malloc((size_t)n_threads * sizeof(pthread_t));
    Chunk *chunks = malloc((size_t)n_threads * sizeof(Chunk));
    int base = n / n_threads, rem = n % n_threads, cur = 0;

    for (int t = 0; t < n_threads; t++) {
        int size = base + (t < rem ? 1 : 0);
        chunks[t].start = cur;
        chunks[t].end = cur + size;
        chunks[t].thread_id = t;
        chunks[t].fn = fn;
        chunks[t].ctx = ctx;
        cur += size;
        pthread_create(&tids[t], NULL, run_chunk, &chunks[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(tids[t], NULL);

    free(tids);
    free(chunks);
}

int default_n_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n >= 1) ? (int)n : 1;
}
