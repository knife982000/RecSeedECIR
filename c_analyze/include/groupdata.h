#ifndef GROUPDATA_H
#define GROUPDATA_H

#include "csvio.h"

typedef struct {
    int seed;
    CsvTable *val;
    CsvTable *test;
} SeedEntry;

typedef struct {
    char *name;
    SeedEntry *seeds;
    int n_seeds;
} ConfigEntry;

typedef struct {
    ConfigEntry *configs;
    int n_configs;
} GroupData;

/* Loads results_dir/group_name/{config}/metrics_{config}_seed_{N}.csv (and
 * the matching metrics_val_*) for every config subdirectory and seed found,
 * mirroring analyze.py's load_group(). Configs are sorted alphabetically;
 * seeds within a config are sorted ascending by seed number. */
GroupData *group_load(const char *results_dir, const char *group_name);

void group_free(GroupData *g);

/* Returns a new GroupData with every config/seed's val & test tables
 * restricted to users in `keep` (see csv_table_filter_users) -- used to
 * run the same analysis suite on a single user-popularity segment. */
GroupData *group_filter_users(const GroupData *g, const long *keep, int n_keep);

/* List of (model,dataset,confname)-named subdirectories of results_dir
 * matching the optional model/dataset filters (mirrors discover_groups()).
 * Returns a newly allocated array of newly allocated strings; *n_out is set
 * to the count. */
char **discover_groups(const char *results_dir, const char *model_filter,
                        const char *dataset_filter, int *n_out);

void free_string_list(char **list, int n);

#endif
