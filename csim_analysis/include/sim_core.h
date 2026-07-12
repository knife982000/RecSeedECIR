#ifndef SIM_CORE_H
#define SIM_CORE_H

#include "recsio.h"  /* ITEM_STR_LEN */

#define MAX_SEEDS   64
#define MAX_PAIRS   2016   /* C(64,2) */
#define MAX_METRICS 32
#define MAX_CONFIGS 256

/* Per-seed-pair result */
typedef struct {
    int    seed_a, seed_b;
    int    n_users;
    double mean_jaccard;
    double mean_ao;
} PairResult;

/* Per-item exposure entry */
typedef struct {
    long item_id;                   /* parse_id() value, for matching only */
    char item_str[ITEM_STR_LEN];    /* original item id text, for output */
    int  exposure_count;
} ItemExposure;

/* All results for one config × split */
typedef struct {
    char name[512];

    PairResult    *pairs;   /* n_pairs entries (heap-allocated) */
    int            n_pairs;
    int            n_seeds;

    ItemExposure  *items;   /* n_items entries, sorted by item_id */
    int            n_items;

    /* summary aggregates (across pairs) */
    double jacc_mean, jacc_std, jacc_min, jacc_max;
    double ao_mean,   ao_std,   ao_min,   ao_max;

    int    k;  /* recommendation list depth used for this config's analysis */

    /* item stability summary */
    int    n_items_seen;
    double pct_always;
    double pct_unstable;
    double mean_exposure_rate_unstable;

    /* performance means (from metrics_*.csv) */
    char   perf_names[MAX_METRICS][64];
    double perf_means[MAX_METRICS];
    int    n_perf;

    int valid;  /* 1 = computed, 0 = skipped (< 2 seeds) */
} ConfigResult;

/* Discover sorted config subdirectory names that contain recs files. */
char **discover_configs(const char *group_dir, int *n_out);

/* Discover sorted group directory names filtered by model/dataset. */
char **discover_groups(const char *results_dir,
                       const char *model_filter,
                       const char *dataset_filter,
                       int *n_out);
void free_string_list(char **list, int n);

/* Run the full analysis for one config × split.
 * Fills *res (caller allocates).  res->valid = 0 if < 2 seeds found. */
void analyze_config_split(const char *group_dir, const char *config_name,
                          const char *split, int k,
                          ConfigResult *res);

/* Write all 6 output CSVs for one group × split to out_dir/group/. */
void write_split_csvs(ConfigResult *results, int n_configs,
                      const char *out_dir, const char *group,
                      const char *split);

#endif
