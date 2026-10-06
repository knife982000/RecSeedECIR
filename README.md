# RecSeed

Study of the impact of random seeds on recommender systems. Uses [RecBole](https://recbole.io/) as the training backend and separates two sources of randomness:

- **Dataset seed** — controls train/valid/test splitting (held fixed across a study).
- **Model seeds** — control weight initialisation (varied to measure sensitivity).

Statistical tests (Wilcoxon, Friedman) then determine whether observed metric differences across seeds or hyperparameter configurations are signal or noise.

---

## Repository structure

```
dataset/                      Raw RecBole-format datasets (.inter / .item / .user)
dataset_conf/                 RecBole YAML configs per dataset (split strategy, eval protocol)
model_hyper/                  Hyperparameter grid search spaces per model (lists of values)
config/                       Generated per-trial configs (output of gen_configs.py, git-ignored)
supplementary_results/        Relevant results for the paper.
ecir_paper/                   Scripts that build every table, figure and number of the ECIR paper (see ecir_paper/README.md)

gen_configs.py                Generate config/ from dataset_conf × model_hyper Cartesian product
run_seeds.py                  Run one (model, dataset, hyperparameter config) × N seeds

launch.sh                     Submit one Slurm job per config (singularity / sbatch)
launch_local.sh               Run experiments locally, N configs at a time (apptainer)
check_missing.sh              List configs/seeds that have not completed

analyze.sh                    Run analyze.py + plot.py (statistical analysis + figures)
sim_analyze.sh                Run sim_analysis.py + sim_plot.py (cross-seed list agreement)
analyze_per_group.sh          Run per-user-popularity-group analysis + figures
crossregret_test.py           Test whether same-seed selection generalises better than cross-seed (paired Wilcoxon)
divergence_analysis.py        Test popularity-driven cross-seed recommendation divergence (H1/H2/H3)

recseed.def                   Singularity definition file
```

---

## Setup

### 1. Build the container

```bash
singularity build --fakeroot recseed.sif recseed.def
```

The image is based on Python 3.14 and bundles RecBole, PyTorch, NumPy, pandas, and SciPy. No local installation is needed.

### 2. Download datasets

Place RecBole-format dataset folders under `dataset/`:

| Folder | Dataset |
|---|---|
| `ml-1m` | MovieLens 1M |
| `Amazon-All-Beauty` | Amazon All Beauty |
| `steam-merged` | Steam (game interactions) |

Datasets can be download from RecBole [Download Datasets](https://recbole.io/docs/v1.1.1/user_guide/data/dataset_download.html).

### 3. Generate configs

```bash
python gen_configs.py
```

Creates one YAML file per (dataset × model × hyperparameter point) under `config/`. Output layout: `config/{model}_{dsname}_{confname}/{run_name}.yaml`.

---

## Running experiments

### On a Slurm cluster

```bash
bash launch.sh [--model BPR] [--dataset ml-1m] [--num-seeds 10] [--dataset-seed 42]
```

Submits one job per config; skips configs whose last seed metrics file already exists.

### Locally (no Slurm)

```bash
bash launch_local.sh [--parallel 2] [--model BPR] [--dataset ml-1m]
```

Runs `apptainer exec` directly, up to `--parallel` experiments at a time (default 1).

### Common options (all launch scripts)

| Option | Default | Description |
|---|---|---|
| `--model MODEL` | all | Filter to one model |
| `--dataset DATASET` | all | Filter to one dataset |
| `--num-seeds N` | 10 | Model-init seeds per config |
| `--dataset-seed SEED` | 42 | Dataset split seed |
| `--config-dir DIR` | `config` | Root of generated config tree |
| `--results-dir DIR` | `results` | Root for experiment output |
| `--logs-dir DIR` | `logs` | stdout/stderr directory |

---

## Checking and relaunching missing experiments

**List configs with incomplete seeds:**

```bash
bash check_missing.sh [--model BPR] [--dataset ml-1m] [--num-seeds 10]
```

Output shows missing seed numbers per config and a summary count.

---

## Output files

All outputs land under `results/{model}_{dsname}_{confname}/{run_name}/`.

| File | Description |
|---|---|
| `metrics_{run_name}_seed_N.csv` | Per-user test metrics for seed N |
| `metrics_val_{run_name}_seed_N.csv` | Per-user validation metrics |
| `recs_{run_name}_seed_N.csv` | Test top-k recommendation lists |
| `recs_val_{run_name}_seed_N.csv` | Validation top-k recommendation lists |
| `scores_{run_name}_seed_N.csv` | Test scores + labels (value models) |
| `ground_truth.csv` | Test ground truth (shared across seeds) |
| `ground_truth_val.csv` | Validation ground truth |
| `summary_{run_name}.jsonl` | One JSON record per seed: metrics, elapsed time, GPU, hostname; includes `error`/`traceback` on failure |

---

## Reproducing the ECIR paper

The paper's tables, figures and in-text numbers are built by the scripts in
[`ecir_paper/`](ecir_paper/). Run them after the experiments and the analyses below.
[`ecir_paper/README.md`](ecir_paper/README.md) explains how to rebuild and check them. It also
maps each section, figure and table of the paper to the script that produces it.

---

## Analysis

More information on the analysis, metrics, and file output format can be found in [metrics.md](metrics.md).

### Metric analysis

```bash
bash analyze.sh [--model BPR] [--dataset ml-1m] [--metrics ndcg@10 recall@10] [--no-figures]
```

Runs `analyze.py` (seed consistency, config comparison matrices, val→test generalisation) and `plot.py`. Output goes to `analysis/` and `figures/`.

### Cross-seed recommendation agreement

```bash
bash sim_analyze.sh [--model BPR] [--dataset ml-1m] [--k 10] [--no-figures]
```

Runs `sim_analysis.py` (Jaccard@k, Average Overlap, item exposure stability across seed pairs) and `sim_plot.py`. Output goes to `sim_analysis/` and `figures_sim/`.

### Per-user-popularity-group analysis

```bash
bash analyze_per_group.sh [--model BPR] [--dataset ml-1m] [--no-figures]
```

Segments users into Niche / Diverse / Blockbuster-focused (Abdollahpouri et al.) and re-runs the full analysis within each segment. Output goes to `analysis_per_group/` and `figures_per_group/`.

### Cross-seed regret test

```bash
python3 crossregret_test.py [--models BPR NeuMF] [--datasets ml-1m] [--parallel 12]
```

Tests whether same-seed (diagonal) val→test regret is lower than cross-seed (off-diagonal) regret — i.e. whether picking a configuration via a seed's own validation ranking generalises better to that seed's own test split than to another seed's. Reads `results/{group}/{config}/metrics_{config}_seed_{N}.csv`/`metrics_val_..._seed_{N}.csv` directly (not `analyze.py`'s `analysis/` output — computing the same val→test oracle-regret quantity fresh, at full float64 precision, avoids depending on `analyze.py` having already run and avoids inheriting its internal rounding); one-sided paired Wilcoxon signed-rank test per group (Holm-adjusted within the family) plus a pooled test across all groups, on both absolute regret and relative regret (% of that eval seed's own oracle score — the latter is what stays comparable when pooling across groups whose oracle scores differ by orders of magnitude). Output goes to `crossregret_test/`.

### Popularity-driven divergence analysis

```bash
python3 divergence_analysis.py [--model BPR] [--dataset ml-1m] [--k 10] [--parallel 12]
```

Tests three hypotheses about training-set item popularity as a driver of cross-seed recommendation (dis)agreement: **H1** popular items are more likely to reappear in the same user's recommendations across seeds (Mann-Whitney U); **H2** popular items are recommended by more seeds overall (Spearman); **H3** users with larger training profiles get more stable (higher-Jaccard) recommendations across seeds (Spearman). Reads top-k recommendation lists from `results/` and item popularity/user profile size from `dataset/{dataset}/{dataset}.inter`. Output goes to `divergence_analysis/`.

### Common analysis options

| Option | Default | Description |
|---|---|---|
| `--model MODEL` | all | Filter to one model |
| `--dataset DATASET` | all | Filter to one dataset |
| `--metrics M [M ...]` | all five | Metrics to analyse |
| `--alpha FLOAT` | 0.05 | Significance threshold |
| `--no-figures` | off | Skip figure generation |

### Faster C implementation for analysis

A faster C version of the analysis is also provided. To use them, you need to compile the C code found in the folders `c_analysis`, `c_analysis_per_group`, and `csim_analysis`. It represent a substancial speed up for the analysis, but you need to call separatedly the `plot.py` script.

---

## Models

Hyperparameter grids are defined in `model_hyper/`:

| File | Model |
|---|---|
| `BPR.yaml` | Bayesian Personalised Ranking |
| `NeuMF.yaml` | Neural Matrix Factorisation |
| `SASRec.yaml` | Self-Attentive Sequential Recommendation |
| `BERT4Rec.yaml` | BERT-based Sequential Recommendation |

---

## Statistical methods

- **Seed consistency**: Friedman test across seeds for each (config, metric).
- **Config comparison**: Wilcoxon signed-rank tests (two-sided), one test per config pair.
- **Effect sizes**: rank-biserial correlation and Cohen's d.
- **Multiple-comparison correction**: FDR-BH by default; Bonferroni and Holm also supported.
