/* sim_analysis.c — CLI entry point for csim_analysis.
 * C port of sim_analysis.py (cross-seed recommendation agreement). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sim_core.h"
#include "threadpool.h"
#include "util.h"

/* Per-config parallel context */
typedef struct {
    const char   *group_dir;
    const char   *split;
    int            k;
    char         **config_names;
    ConfigResult  *results;    /* pre-allocated, one slot per config */
} ParCtx;

static void config_worker(int start, int end, int thread_id, void *ctx) {
    (void)thread_id;
    ParCtx *pc = (ParCtx *)ctx;
    for (int ci = start; ci < end; ci++) {
        analyze_config_split(pc->group_dir, pc->config_names[ci],
                             pc->split, pc->k, &pc->results[ci]);
    }
}

int main(int argc, char **argv) {
    const char *results_dir   = "results";
    const char *out_dir       = "sim_analysis";
    const char *model_filter  = "";
    const char *dataset_filter = "";
    int k        = 10;
    int n_threads = default_n_threads();

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--results-dir")  && i+1 < argc) results_dir    = argv[++i];
        else if (!strcmp(argv[i], "--out-dir")       && i+1 < argc) out_dir        = argv[++i];
        else if (!strcmp(argv[i], "--model")         && i+1 < argc) model_filter   = argv[++i];
        else if (!strcmp(argv[i], "--dataset")       && i+1 < argc) dataset_filter = argv[++i];
        else if (!strcmp(argv[i], "--k")             && i+1 < argc) k              = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads")       && i+1 < argc) n_threads      = atoi(argv[++i]);
    }

    int     n_groups;
    char  **groups = discover_groups(results_dir, model_filter, dataset_filter, &n_groups);
    printf("Found %d group(s)\n", n_groups);

    for (int gi = 0; gi < n_groups; gi++) {
        printf("\n============================================================\n");
        printf("  Group: %s\n", groups[gi]);
        printf("============================================================\n");

        /* Skip-if-exists check. */
        char marker[4096];
        snprintf(marker, sizeof(marker), "%s/%s/pairwise_test.csv", out_dir, groups[gi]);
        if (path_exists(marker)) {
            printf("  Already analysed (found %s). Skipping.\n", marker);
            continue;
        }

        char group_dir[4096];
        snprintf(group_dir, sizeof(group_dir), "%s/%s", results_dir, groups[gi]);

        int    n_configs;
        char **configs = discover_configs(group_dir, &n_configs);
        if (n_configs == 0) {
            printf("  No configs with recs files found.\n");
            continue;
        }
        printf("  %d config(s), k=%d\n", n_configs, k);

        ConfigResult *results = calloc((size_t)n_configs, sizeof(ConfigResult));

        for (int split_i = 0; split_i < 2; split_i++) {
            const char *split = (split_i == 0) ? "test" : "val";

            ParCtx ctx = {
                .group_dir    = group_dir,
                .split        = split,
                .k            = k,
                .config_names = configs,
                .results      = results,
            };
            parallel_for(n_configs, n_threads, config_worker, &ctx);

            /* Print per-config summary. */
            int n_valid = 0;
            for (int ci = 0; ci < n_configs; ci++) {
                if (!results[ci].valid) {
                    printf("    [%s] %s: fewer than 2 seeds, skipping.\n",
                           split, configs[ci]);
                } else {
                    printf("    [%s] %s: %d seed pair(s).\n",
                           split, configs[ci], results[ci].n_pairs);
                    n_valid++;
                }
            }

            if (n_valid > 0)
                write_split_csvs(results, n_configs, out_dir, groups[gi], split);

            /* Free per-config heap data so results array can be reused for next split. */
            for (int ci = 0; ci < n_configs; ci++) {
                free(results[ci].pairs);
                free(results[ci].items);
                results[ci].pairs = NULL;
                results[ci].items = NULL;
                results[ci].valid = 0;
            }
        }

        free(results);
        free_string_list(configs, n_configs);
    }

    free_string_list(groups, n_groups);
    printf("\nDone.\n");
    return 0;
}
