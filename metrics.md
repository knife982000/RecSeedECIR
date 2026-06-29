# Metrics reference

This document covers all metrics produced by `analyze.py` / `analyze_per_group.py` and `sim_analysis.py`.

---

## RecBole evaluation metrics

These are computed per user by RecBole during training and saved to `metrics_*_seed_N.csv`. All are evaluated at cut-off k=10 by default.

| Metric | Formula (per user) | What it measures |
|---|---|---|
| `ndcg@10` | $\frac{\text{DCG}}{\text{IDCG}}$, positions weighted by $\frac{1}{\log_2(\text{rank}+1)}$ | Ranking quality; rewards putting relevant items higher |
| `recall@10` | $\frac{\|R \cap \text{top-}k\|}{\|R\|}$ | Fraction of all relevant items retrieved |
| `hit@10` | $\mathbf{1}[\exists\text{ relevant item in top-}k]$ | Whether the user got at least one good recommendation |
| `precision@10` | $\frac{\|R \cap \text{top-}k\|}{k}$ | Fraction of recommended items that are relevant |
| `mrr@10` | $\frac{1}{\text{rank of first relevant item}}$ (0 if none in top-$k$) | Quality of the single best hit |

All per-user values are averaged across users to produce the scalar reported in `summary_*.jsonl`.

---

## Seed consistency (analyze.py — analysis 1)

Answers: *does the choice of model seed affect the per-user metric distribution?*

Because the dataset seed is fixed, the same users appear in every seed run. This makes it a **repeated-measures** design, so the Friedman test is used instead of Kruskal-Wallis (which would ignore the pairing).

| Output column | Meaning |
|---|---|
| `chi2_stat` | Friedman $\chi^2$ statistic |
| `p_value` | Two-sided p-value |
| `significant` | True if $p < \alpha$ |
| `n_seeds` | Number of seeds entering the test |
| `n_users` | Users present in all seeds (intersection) |

One row per (config, split, metric).

---

## Config comparison matrices (analyze.py — analysis 2)

Answers: *across all seeds, how often does config A outperform config B?*

For each ordered pair (row config i, col config j) and each split:

| Output | Meaning |
|---|---|
| `count_row_higher[i,j]` | Number of cross-seed combinations $(s_i, s_j)$ where $\text{mean}(c_i, s_i) > \text{mean}(c_j, s_j)$ |
| `sig_row_higher[i,j]` | True if Wilcoxon (one-sided, $H_1: i > j$) is significant at $\alpha$, tested on per-user means averaged over all seeds |
| `count_col_higher[i,j]` | Same but counting the reverse direction ($j > i$) |
| `sig_col_higher[i,j]` | Significance of the reverse direction |

Total combinations per pair = $n_\text{seeds}(i) \times n_\text{seeds}(j)$. Significance is tested on seed-averaged per-user scores, not on seed-level means, giving a more powerful test.

---

## Val→test generalisation matrix (analyze.py — analysis 3)

Answers: *when config A beats config B on validation, does it also beat it on test?*

For each ordered pair (row i, col j), over all cross-seed combinations (sᵢ, sⱼ):

| Output | Meaning |
|---|---|
| `n_val_higher[i,j]` (a) | Combinations where $\text{mean\_val}(i, s_i) > \text{mean\_val}(j, s_j)$ |
| `n_both_higher[i,j]` (b) | Combinations where val is higher AND test is higher |
| `n_both_sig[i,j]` (c) | Combinations where Wilcoxon is significant in **both** val and test simultaneously — concordance count |

$b/a$ is the generalisation rate: how reliably a validation win predicts a test win. $c/a$ is the stricter version: how often are both wins statistically significant.

---

## Validation-test rank correlation (analyze.py — analysis 4)

Answers: *is validation a reliable guide for hyperparameter selection?*

Computed per seed: rank all configs by their mean validation score, rank them by mean test score, then compute Spearman ρ.

| Output column | Meaning |
|---|---|
| `spearman_rho` | Spearman rank correlation between config rankings on val and test |
| `p_value` | Significance of the correlation |
| `n_configs` | Configs with data for this seed |

High $\rho$ (close to 1) means the config that looks best on validation is also the best on test — validation is a reliable proxy.

---

## Oracle regret (analyze.py — analysis 5)

Answers: *how much do you lose by picking the best-by-validation config instead of the true best-by-test config?*

Computed per seed: pick the config with the highest validation score (the "chosen" config), then compare its test score to the best possible test score (the oracle).

| Output column | Meaning |
|---|---|
| `best_val_config` | Config selected by validation |
| `val_score` | Its validation score |
| `test_score_chosen` | Its test score |
| `test_score_oracle` | Best test score achievable across all configs |
| `absolute_regret` | $\text{oracle} - \text{chosen\_test}$ |
| `relative_regret_pct` | $100 \times \frac{\text{oracle} - \text{chosen\_test}}{\text{oracle}}$ |

---

## Cross-seed regret (analyze.py — analysis 5b)

Extension of oracle regret: the config is selected using seed s_sel, but evaluated on a **different** seed s_eval. This separates selection noise from evaluation noise.

| Output column | Meaning |
|---|---|
| `selection_seed` | Seed used to pick the best config |
| `eval_seed` | Seed used to evaluate it |
| `val_val_abs_regret` | Regret measured on eval seed's **validation** scores |
| `val_test_abs_regret` | Regret measured on eval seed's **test** scores |
| `val_val_rel_regret_pct` | Relative version of val→val regret |
| `val_test_rel_regret_pct` | Relative version of val→test regret |

---

## Top-k selection overlap (analyze.py — analysis 6)

Answers: *do the top-k configs by validation overlap with the top-k by test?*

Computed per seed at $k \in \{1, 3, 5\}$:

$$\text{top-}k\text{\_overlap} = \frac{|\text{top-}k_\text{val} \cap \text{top-}k_\text{test}|}{k}$$

1.0 means perfect agreement; 0.0 means the two top-$k$ sets are disjoint.

---

## All-pairs instance comparison (analyze.py — analysis 7)

Each row is one unordered pair of model instances (config₁, seed₁) vs (config₂, seed₂), covering both same-config pairs (seed variability) and cross-config pairs (hyperparameter effect). Pairs are in canonical order to avoid duplicates.

| Output column | Meaning |
|---|---|
| `val_mean_c1/c2` | Mean validation metric for each instance |
| `test_mean_c1/c2` | Mean test metric |
| `val_diff` | val_mean_c1 − val_mean_c2 |
| `test_diff` | test_mean_c1 − test_mean_c2 |
| `W_val` / `W_test` | Wilcoxon statistic ($H_1$: instance 1 > instance 2) |
| `p_val` / `p_test` | p-value for each split |
| `sig_val` / `sig_test` | True if $p < \alpha$ |

---

## Cross-seed recommendation agreement (sim_analysis.py)

These metrics measure how similar two top-k recommendation lists are when the same model is trained with different random seeds.

### Jaccard@k

$$\text{Jaccard@}k(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

Treats each top-k list as a set. Rank-agnostic: only set membership matters, not the order within the list. Range: 0–1.

Random baseline (two independent uniform lists from a catalogue of $N$ items):

$$\mathbb{E}[\text{Jaccard}] = \frac{k}{2N - k}$$

### Average Overlap @ k (AO@k)

$$\text{AO@}k(A, B) = \frac{1}{k} \sum_{i=1}^{k} \frac{|A_{:i} \cap B_{:i}|}{i}$$

Jaccard computed at every prefix length $i$, then averaged. Rank-sensitive: disagreements near rank 1 penalise the score more than disagreements at rank $k$.

- $\text{AO} > \text{Jaccard}$ → the seeds agree more at the top of the list than at the bottom.
- $\text{AO} < \text{Jaccard}$ → instability is concentrated near rank 1 (worse).

Random baseline:

$$\mathbb{E}[\text{AO}] = \frac{k + 1}{2N}$$

### Vs-random test

One-sample t-test of each config's pairwise Jaccard (or AO) values against the theoretical random baseline. A significant result means the model's cross-seed agreement is higher than pure chance.

| Output column | Meaning |
|---|---|
| `random_jaccard_baseline` / `random_ao_baseline` | Theoretical expected value under random recommendations |
| `t_jaccard` / `t_ao` | t-statistic |
| `p_jaccard` / `p_ao` | p-value (one-sample t-test) |

### Item exposure stability

Shifts from a pairwise view to a per-item view across all seeds. For each item, `exposure_count` is the number of seeds in which it appears in at least one user's top-k list. Items never recommended in any seed are excluded from the table.

$$\text{exposure\_rate} = \frac{\text{exposure\_count}}{n_\text{seeds}}$$

| Output column | Meaning |
|---|---|
| `n_items_seen` | Distinct items recommended in at least one seed — denominator for the percentages |
| `pct_always` | % of seen items with exposure_count = n_seeds (recommended in every seed) |
| `pct_unstable` | % of seen items with 0 < exposure_count < n_seeds (appear in some seeds but not others) |
| `mean_exposure_rate_unstable` | Among unstable items, the average fraction of seeds they appear in |

`pct_always + pct_unstable = 100%` because items with exposure_count = 0 are not in the table.

`mean_exposure_rate_unstable` distinguishes two kinds of instability: a low value means most unstable items are near-flukes (appear in very few seeds); a high value means they are near-always recommended but not quite consistent (sit right on the decision boundary).

---

## Multiple-comparison correction

Whenever multiple Wilcoxon or Friedman tests are run together, p-values are adjusted to control the false discovery rate. The default method is **FDR-BH** (Benjamini-Hochberg); `--correction bonferroni` and `--correction holm` are also supported via `analyze.sh`.

---

## Output files

In file name patterns below, `{metric}` is the metric name with `@` replaced by `at` (e.g. `ndcg@10` → `ndcgat10`), `{split}` is `val` or `test`, and `{group}` is `{model}_{dsname}_{confname}`.

### Experiment outputs — `run_seeds.py`

Written to `results/{group}/{run_name}/`.

| File | Description |
|---|---|
| `metrics_{run_name}_seed_N.csv` | Per-user **test** metrics for seed N; one row per user |
| `metrics_val_{run_name}_seed_N.csv` | Per-user **validation** metrics |
| `recs_{run_name}_seed_N.csv` | Test top-k recommendation lists |
| `recs_val_{run_name}_seed_N.csv` | Validation top-k recommendation lists |
| `scores_{run_name}_seed_N.csv` | Test scores + labels (non-ranking models) |
| `scores_val_{run_name}_seed_N.csv` | Validation scores + labels |
| `ground_truth.csv` | Test ground truth; written once, shared across seeds |
| `ground_truth_val.csv` | Validation ground truth |
| `summary_{run_name}.jsonl` | One JSON record per seed: mean metrics, elapsed time, GPU, hostname; includes `error` and `traceback` on failure. The last record per seed is authoritative (earlier error records may exist for retried seeds). |

The skip-on-resume check uses `metrics_{run_name}_seed_N.csv` — if it exists the seed is not re-run.

---

### Analysis outputs — `analyze.py`

Written to `analysis/{group}/`.

| File | Description |
|---|---|
| `seed_consistency.csv` | Friedman test results; one row per (config, split, metric) |
| `seed_consistency.tex` | LaTeX version of the above |
| `comparison_{split}_{direction}_{metric}_count.csv` | Win-count matrix (configs × configs); `direction` is `row_higher` or `col_higher` |
| `comparison_{split}_{direction}_{metric}_sig.csv` | Significance matrix (0/1) for the same direction |
| `comparison_{split}_{direction}_{metric}.tex` | LaTeX combined table |
| `cross_split_{key}_{metric}.csv` | Val→test generalisation matrix; `key` is `n_val_higher`, `n_both_higher`, or `n_both_sig` |
| `cross_split_{metric}.tex` | LaTeX table combining all three keys |
| `rank_correlation_{metric}.csv` | Spearman ρ between val and test config rankings, per seed |
| `rank_correlation_{metric}.tex` | LaTeX version |
| `regret_{metric}.csv` | Oracle regret per seed |
| `regret_{metric}.tex` | LaTeX version |
| `cross_regret_{metric}.csv` | Cross-seed regret; one row per (selection seed, eval seed) pair |
| `cross_regret_{metric}.tex` | LaTeX version |
| `topk_overlap_{metric}.csv` | Top-k val/test config overlap per seed at k∈{1,3,5} |
| `topk_overlap_{metric}.tex` | LaTeX version |
| `pairwise_{metric}.csv` | All-pairs instance comparison; one row per unordered (config, seed) pair |
| `pairwise_{metric}.tex` | LaTeX version |

---

### Figure outputs — `plot.py`

Written to `figures/{group}/`.

| File | Description |
|---|---|
| `seed_variability_{metric}.pdf` | Per-config mean metric per seed, val vs test |
| `val_test_scatter_{metric}.pdf` | Val mean vs test mean per (config, seed); colour = seed |
| `val_test_scatter_by_config_{metric}.pdf` | Same scatter; colour = config |
| `rank_correlation_{metric}.pdf` | Spearman ρ per seed (bar chart) |
| `regret_{metric}.pdf` | Oracle regret per seed (bar chart) |
| `cross_regret_{metric}.pdf` | Cross-seed regret distribution |
| `topk_overlap_{metric}.pdf` | Top-k val/test overlap per seed |
| `comparison_heatmap_{metric}.pdf` | Fraction of seed combinations where row config > col config (val + test) |
| `cross_split_consistency_{metric}.pdf` | Fraction of combinations consistent val→test |
| `seed_std_summary_{metric}.pdf` | Per-config standard deviation of metric across seeds |
| `pairwise_scatter_{metric}.pdf` | val_diff vs test_diff for all unordered instance pairs; colour = significance category |
| `pairwise_scatter_cross_config_{metric}.pdf` | Same scatter restricted to cross-config pairs |
| `pairwise_pvalue_scatter_{metric}.pdf` | p-value scatter (val vs test) for all pairs |
| `pairwise_pvalue_scatter_cross_config_{metric}.pdf` | Same restricted to cross-config pairs |

---

### Sim analysis outputs — `sim_analysis.py`

Written to `sim_analysis/{group}/`.

| File | Description |
|---|---|
| `pairwise_{split}.csv` | One row per (config, seed_a, seed_b): mean Jaccard and AO for that seed pair |
| `summary_{split}.csv` | One row per config: mean, std, min, max of Jaccard and AO across all seed pairs |
| `item_stability_{split}.csv` | One row per (config, item): exposure_count, exposure_rate |
| `config_stats_{split}.csv` | One row per config: vs-random t-test results for Jaccard and AO, plus stability summary (pct_always, pct_unstable, mean_exposure_rate_unstable) |
| `global_stats_{split}.csv` | Single row: Kruskal-Wallis H and p-value testing whether Jaccard/AO differs across configs |
| `perf_corr_{split}.csv` | Spearman ρ between each config's mean performance and its within-config mean Jaccard/AO (seed consistency); one row per evaluation metric |

---

### Sim figure outputs — `sim_plot.py`

Written to `figures_sim/{group}/`.

| File | Description |
|---|---|
| `agreement_bars_{split}.pdf` | Mean Jaccard and AO per config, sorted, with std error bars |
| `perf_vs_agreement_{split}.pdf` | Scatter of mean performance vs mean Jaccard/AO across configs |
| `item_exposure_{split}.pdf` | Stacked bar: items grouped by how many seeds recommend them (1 … n_seeds) |
| `seed_heatmap_{split}.pdf` | Seeds × seeds heatmap of mean pairwise Jaccard |
