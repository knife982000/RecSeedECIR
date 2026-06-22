/* analyze.c -- CLI entry point. C port of analyze.py (CSV outputs only;
 * LaTeX table generation is out of scope for this port). The actual
 * analysis routines live in analysis_core.c, shared with
 * analyze_per_group.c. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "groupdata.h"
#include "analysis_core.h"
#include "threadpool.h"
#include "util.h"

int main(int argc, char **argv) {
    const char *results_dir = "results";
    const char *analysis_dir = "analysis";
    const char *model_filter = "";
    const char *dataset_filter = "";
    char *metrics[16]; int n_metrics = 0;
    double alpha = 0.05;
    int n_threads = default_n_threads();

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--results-dir") && i + 1 < argc) results_dir = argv[++i];
        else if (!strcmp(argv[i], "--analysis-dir") && i + 1 < argc) analysis_dir = argv[++i];
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model_filter = argv[++i];
        else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) dataset_filter = argv[++i];
        else if (!strcmp(argv[i], "--alpha") && i + 1 < argc) alpha = atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--metrics")) {
            while (i + 1 < argc && argv[i + 1][0] != '-') metrics[n_metrics++] = argv[++i];
        }
    }
    if (n_metrics == 0) metrics[n_metrics++] = "ndcg@10";

    int n_groups;
    char **groups = discover_groups(results_dir, model_filter, dataset_filter, &n_groups);
    printf("Found %d group(s)\n", n_groups);

    for (int gi = 0; gi < n_groups; gi++) {
        printf("\n=== Group: %s ===\n", groups[gi]);

        char out_dir[4096], marker[4160];
        snprintf(out_dir, sizeof(out_dir), "%s/%s", analysis_dir, groups[gi]);
        snprintf(marker, sizeof(marker), "%s/seed_consistency.csv", out_dir);
        if (path_exists(marker)) {
            printf("  Already analysed (found %s). Skipping.\n", marker);
            continue;
        }

        GroupData *g = group_load(results_dir, groups[gi]);
        if (g->n_configs == 0) { printf("  No data found.\n"); group_free(g); continue; }

        analyze_full_group(g, metrics, n_metrics, alpha, n_threads, out_dir);
        group_free(g);
    }
    free_string_list(groups, n_groups);
    return 0;
}
