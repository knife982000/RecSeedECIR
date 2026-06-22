#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include "groupdata.h"

static int cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int is_dir(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return S_ISDIR(st.st_mode);
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

/* Sorted list of subdirectory names of `path`. */
static char **list_subdirs(const char *path, int *n_out) {
    DIR *d = opendir(path);
    if (!d) { *n_out = 0; return NULL; }

    int cap = 64, n = 0;
    char **names = malloc((size_t)cap * sizeof(char *));
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char full[4096];
        snprintf(full, sizeof(full), "%s/%s", path, ent->d_name);
        if (!is_dir(full)) continue;
        if (n >= cap) { cap *= 2; names = realloc(names, (size_t)cap * sizeof(char *)); }
        names[n++] = strdup(ent->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof(char *), cmp_str);
    *n_out = n;
    return names;
}

char **discover_groups(const char *results_dir, const char *model_filter,
                        const char *dataset_filter, int *n_out) {
    int n_dirs;
    char **dirs = list_subdirs(results_dir, &n_dirs);

    char **groups = malloc((size_t)n_dirs * sizeof(char *));
    int n = 0;
    for (int i = 0; i < n_dirs; i++) {
        const char *name = dirs[i];
        const char *us1 = strchr(name, '_');
        if (!us1) { free(dirs[i]); continue; }

        size_t model_len = (size_t)(us1 - name);
        const char *rest = us1 + 1;
        const char *us2 = strchr(rest, '_');
        size_t ds_len = us2 ? (size_t)(us2 - rest) : strlen(rest);

        int model_ok = 1, ds_ok = 1;
        if (model_filter && model_filter[0]) {
            model_ok = (strlen(model_filter) == model_len &&
                        strncmp(name, model_filter, model_len) == 0);
        }
        if (dataset_filter && dataset_filter[0]) {
            ds_ok = (strlen(dataset_filter) == ds_len &&
                     strncmp(rest, dataset_filter, ds_len) == 0);
        }
        if (model_ok && ds_ok) groups[n++] = dirs[i];
        else free(dirs[i]);
    }
    free(dirs);
    *n_out = n;
    return groups;
}

void free_string_list(char **list, int n) {
    for (int i = 0; i < n; i++) free(list[i]);
    free(list);
}

static int cmp_seed_entry(const void *a, const void *b) {
    return ((const SeedEntry *)a)->seed - ((const SeedEntry *)b)->seed;
}

GroupData *group_load(const char *results_dir, const char *group_name) {
    char group_path[4096];
    snprintf(group_path, sizeof(group_path), "%s/%s", results_dir, group_name);

    int n_configs_dir;
    char **config_names = list_subdirs(group_path, &n_configs_dir);

    GroupData *g = malloc(sizeof(GroupData));
    g->configs = malloc((size_t)n_configs_dir * sizeof(ConfigEntry));
    g->n_configs = 0;

    for (int ci = 0; ci < n_configs_dir; ci++) {
        const char *cname = config_names[ci];
        char config_path[4096];
        snprintf(config_path, sizeof(config_path), "%s/%s", group_path, cname);

        char prefix[2048];
        snprintf(prefix, sizeof(prefix), "metrics_%s_seed_", cname);
        size_t prefix_len = strlen(prefix);

        DIR *d = opendir(config_path);
        if (!d) { free(config_names[ci]); continue; }

        int cap = 16, n_seeds = 0;
        SeedEntry *seeds = malloc((size_t)cap * sizeof(SeedEntry));

        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            const char *fn = ent->d_name;
            size_t flen = strlen(fn);
            if (flen < prefix_len + 4) continue;
            if (strncmp(fn, prefix, prefix_len) != 0) continue;
            if (strcmp(fn + flen - 4, ".csv") != 0) continue;
            if (strncmp(fn, "metrics_val_", 12) == 0) continue;  /* skip val files here */

            /* digits between prefix and ".csv" */
            size_t n_digits = flen - 4 - prefix_len;
            if (n_digits == 0) continue;
            char digits[32];
            if (n_digits >= sizeof(digits)) continue;
            memcpy(digits, fn + prefix_len, n_digits);
            digits[n_digits] = '\0';
            char *endp;
            long seed = strtol(digits, &endp, 10);
            if (*endp != '\0') continue;  /* not purely numeric -> not a seed file */

            char test_path[4096], val_path[4096];
            snprintf(test_path, sizeof(test_path), "%s/%s", config_path, fn);
            snprintf(val_path, sizeof(val_path), "%s/metrics_val_%s_seed_%ld.csv",
                     config_path, cname, seed);
            if (!file_exists(val_path)) continue;

            CsvTable *test_tab = csv_table_load(test_path);
            CsvTable *val_tab = csv_table_load(val_path);
            if (!test_tab || !val_tab) { csv_table_free(test_tab); csv_table_free(val_tab); continue; }

            if (n_seeds >= cap) { cap *= 2; seeds = realloc(seeds, (size_t)cap * sizeof(SeedEntry)); }
            seeds[n_seeds].seed = (int)seed;
            seeds[n_seeds].test = test_tab;
            seeds[n_seeds].val = val_tab;
            n_seeds++;
        }
        closedir(d);

        if (n_seeds == 0) { free(seeds); free(config_names[ci]); continue; }
        qsort(seeds, (size_t)n_seeds, sizeof(SeedEntry), cmp_seed_entry);

        g->configs[g->n_configs].name = config_names[ci];
        g->configs[g->n_configs].seeds = seeds;
        g->configs[g->n_configs].n_seeds = n_seeds;
        g->n_configs++;
    }
    free(config_names);
    return g;
}

void group_free(GroupData *g) {
    if (!g) return;
    for (int ci = 0; ci < g->n_configs; ci++) {
        ConfigEntry *c = &g->configs[ci];
        for (int si = 0; si < c->n_seeds; si++) {
            csv_table_free(c->seeds[si].val);
            csv_table_free(c->seeds[si].test);
        }
        free(c->seeds);
        free(c->name);
    }
    free(g->configs);
    free(g);
}

GroupData *group_filter_users(const GroupData *g, const long *keep, int n_keep) {
    GroupData *out = malloc(sizeof(GroupData));
    out->n_configs = g->n_configs;
    out->configs = malloc((size_t)g->n_configs * sizeof(ConfigEntry));

    for (int ci = 0; ci < g->n_configs; ci++) {
        const ConfigEntry *src = &g->configs[ci];
        ConfigEntry *dst = &out->configs[ci];
        dst->name = strdup(src->name);
        dst->n_seeds = src->n_seeds;
        dst->seeds = malloc((size_t)src->n_seeds * sizeof(SeedEntry));
        for (int s = 0; s < src->n_seeds; s++) {
            dst->seeds[s].seed = src->seeds[s].seed;
            dst->seeds[s].val = csv_table_filter_users(src->seeds[s].val, keep, n_keep);
            dst->seeds[s].test = csv_table_filter_users(src->seeds[s].test, keep, n_keep);
        }
    }
    return out;
}
