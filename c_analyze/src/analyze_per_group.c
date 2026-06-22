/* analyze_per_group.c -- CLI entry point. C port of analyze_per_group.py:
 * runs the same analysis suite as analyze.c, but separately for each user
 * popularity segment (Niche / Diverse / Blockbuster-focused, see
 * analyze_user_groups.py / https://ceur-ws.org/Vol-2440/paper4.pdf).
 *
 * Scope note: unlike analyze_per_group.py, this program does NOT compute a
 * missing user_groups/{dataset}_{confname}.json on the fly -- that step
 * depends on RecBole's dataset/splitting pipeline (Python, needs the
 * recseed.sif container), which is out of scope for this C port. If the
 * classification file is missing, this program prints an error naming the
 * expected path and the Python command to generate it, and skips that
 * result group. Run analyze_user_groups.py (or analyze_per_group.sh, which
 * computes it automatically) first.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "groupdata.h"
#include "analysis_core.h"
#include "threadpool.h"
#include "util.h"
#include "jsonmin.h"

typedef struct { const char *label; const char *slug; } Segment;
static const Segment SEGMENTS[3] = {
    { "Niche", "niche" },
    { "Diverse", "diverse" },
    { "Blockbuster-focused", "blockbuster_focused" },
};

/* '{model}_{dsname}_{confname}' -> (model, dsname, confname). Caller-owned
 * buffers must be at least as long as `name`. */
static void parse_group_name(const char *name, char *model, char *dsname, char *confname) {
    const char *us1 = strchr(name, '_');
    size_t model_len = (size_t)(us1 - name);
    memcpy(model, name, model_len); model[model_len] = '\0';

    const char *rest = us1 + 1;
    const char *us2 = strchr(rest, '_');
    size_t ds_len = us2 ? (size_t)(us2 - rest) : strlen(rest);
    memcpy(dsname, rest, ds_len); dsname[ds_len] = '\0';

    strcpy(confname, us2 ? us2 + 1 : "");
}

/* Collects, for one segment, the sorted array of uids (as longs) whose
 * "group" field in the parsed user_groups JSON matches `label`. */
static long *collect_segment_uids(JsonValue *users_obj, const char *label, int *n_out) {
    int cap = 256, n = 0;
    long *uids = malloc((size_t)cap * sizeof(long));
    for (int i = 0; i < users_obj->u.object.n; i++) {
        JsonValue *entry = users_obj->u.object.vals[i];
        JsonValue *group = json_get(entry, "group");
        if (!group || group->type != JSON_STRING) continue;
        if (strcmp(group->u.string, label) != 0) continue;
        if (n >= cap) { cap *= 2; uids = realloc(uids, (size_t)cap * sizeof(long)); }
        uids[n++] = strtol(users_obj->u.object.keys[i], NULL, 10);
    }
    *n_out = n;
    return uids;
}

static void run_result_group(const char *results_dir, const char *analysis_dir,
                              const char *user_groups_dir, const char *group,
                              char **metrics, int n_metrics, double alpha, int n_threads) {
    printf("\n=== Result group: %s ===\n", group);

    char model[256], dsname[256], confname[256];
    parse_group_name(group, model, dsname, confname);
    (void)model;

    int all_done = 1;
    for (int s = 0; s < 3; s++) {
        char marker[4160];
        snprintf(marker, sizeof(marker), "%s/%s/%s/seed_consistency.csv", analysis_dir, group, SEGMENTS[s].slug);
        if (!path_exists(marker)) { all_done = 0; break; }
    }
    if (all_done) {
        printf("  Already analysed (all segments done). Skipping.\n");
        return;
    }

    char ug_path[4096];
    snprintf(ug_path, sizeof(ug_path), "%s/%s_%s.json", user_groups_dir, dsname, confname);
    JsonValue *root = json_parse_file(ug_path);
    if (!root) {
        fprintf(stderr,
                "  Error: user classification not found at %s.\n"
                "  Run analyze_user_groups.py first (or use analyze_per_group.sh, "
                "which computes it automatically), e.g.:\n"
                "    singularity exec --bind \"$(pwd)\":/proj --bind \"$(pwd)/dataset\":/opt/RecBole/dataset \\\n"
                "      --pwd /opt/RecBole recseed.sif python /proj/analyze_user_groups.py \\\n"
                "      --dataset-conf-dir /proj/dataset_conf --out-dir %s\n",
                ug_path, user_groups_dir);
        return;
    }
    JsonValue *users_obj = json_get(root, "users");
    if (!users_obj || users_obj->type != JSON_OBJECT) {
        fprintf(stderr, "  Error: %s has no \"users\" object.\n", ug_path);
        json_free(root);
        return;
    }

    GroupData *g = group_load(results_dir, group);
    if (g->n_configs == 0) {
        fprintf(stderr, "  No result data found.\n");
        group_free(g);
        json_free(root);
        return;
    }

    for (int s = 0; s < 3; s++) {
        int n_uids;
        long *uids = collect_segment_uids(users_obj, SEGMENTS[s].label, &n_uids);
        printf("\n  -- Segment: %s (%d users) --\n", SEGMENTS[s].label, n_uids);
        if (n_uids == 0) { printf("    No users in this segment, skipping.\n"); free(uids); continue; }

        char out_dir[4096], marker[4160];
        snprintf(out_dir, sizeof(out_dir), "%s/%s/%s", analysis_dir, group, SEGMENTS[s].slug);
        snprintf(marker, sizeof(marker), "%s/seed_consistency.csv", out_dir);
        if (path_exists(marker)) {
            printf("    Already analysed (found %s). Skipping.\n", marker);
            free(uids);
            continue;
        }

        GroupData *seg = group_filter_users(g, uids, n_uids);
        free(uids);

        analyze_full_group(seg, metrics, n_metrics, alpha, n_threads, out_dir);
        group_free(seg);
    }

    group_free(g);
    json_free(root);
}

int main(int argc, char **argv) {
    const char *results_dir = "results";
    const char *analysis_dir = "analysis_per_group";
    const char *user_groups_dir = "user_groups";
    const char *model_filter = "";
    const char *dataset_filter = "";
    char *metrics[16]; int n_metrics = 0;
    double alpha = 0.05;
    int n_threads = default_n_threads();

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--results-dir") && i + 1 < argc) results_dir = argv[++i];
        else if (!strcmp(argv[i], "--analysis-dir") && i + 1 < argc) analysis_dir = argv[++i];
        else if (!strcmp(argv[i], "--user-groups-dir") && i + 1 < argc) user_groups_dir = argv[++i];
        else if (!strcmp(argv[i], "--dataset-conf-dir") && i + 1 < argc) i++;  /* accepted, unused (see file header) */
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
        run_result_group(results_dir, analysis_dir, user_groups_dir, groups[gi],
                          metrics, n_metrics, alpha, n_threads);
    }
    free_string_list(groups, n_groups);
    return 0;
}
