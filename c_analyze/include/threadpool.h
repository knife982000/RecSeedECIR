#ifndef THREADPOOL_H
#define THREADPOOL_H

typedef void (*ParallelForFn)(int start, int end, int thread_id, void *ctx);

/* Splits [0,n) into up to n_threads contiguous chunks and runs `fn` on each
 * chunk in its own thread (falls back to n_threads=1 if n<=1 or n_threads<=1). */
void parallel_for(int n, int n_threads, ParallelForFn fn, void *ctx);

int default_n_threads(void);

#endif
