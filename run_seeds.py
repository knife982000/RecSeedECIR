#!/usr/bin/env python3
"""
Run RecBole experiments with a fixed dataset seed and multiple model seeds.

Saves per-user predictions and metrics for both the test and validation splits
so that validation can be studied as a hyperparameter selection signal.

Seeds whose output files already exist are skipped, so the script is safe to
re-run after a partial failure.

Output files in --out-dir:
  metrics_{run_name}_seed_{N}.csv          per-user test metrics
  metrics_val_{run_name}_seed_{N}.csv      per-user validation metrics
  recs_{run_name}_seed_{N}.csv             test top-k recs (ranking models)
  recs_val_{run_name}_seed_{N}.csv         validation top-k recs
  scores_{run_name}_seed_{N}.csv           test scores + labels (value models)
  scores_val_{run_name}_seed_{N}.csv       validation scores + labels
  ground_truth.csv                         test ground truth (shared across seeds)
  ground_truth_val.csv                     validation ground truth (shared across seeds)
  summary_{run_name}.jsonl                 aggregate metrics per seed (appended)

Usage:
    python run_seeds.py --model BPR --dataset ml-100k \\
        --config config/BPR_ml100k/emb128_lr0p001_reg1em5.yaml \\
        --run-name emb128_lr0p001_reg1em5 \\
        --dataset-seed 42 --model-seeds 1 2 3 4 5 \\
        --out-dir results/BPR_ml100k/
"""

import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from logging import getLogger

import numpy as np
import pandas as pd
import torch

from recbole.config import Config
from recbole.data import FullSortEvalDataLoader, create_dataset, data_preparation
from recbole.data.transform import construct_transform
from recbole.utils import (
    EvaluatorType,
    get_environment,
    get_flops,
    get_model,
    get_trainer,
    init_logger,
    init_seed,
    set_color,
)


# ---------------------------------------------------------------------------
# Prediction collection
# ---------------------------------------------------------------------------

def _setup_eval(trainer, eval_data):
    trainer.model.eval()
    if isinstance(eval_data, FullSortEvalDataLoader):
        if trainer.item_tensor is None:
            trainer.item_tensor = (
                eval_data._dataset.get_item_feature().to(trainer.device)
            )
        eval_func = trainer._full_sort_batch_eval
    else:
        eval_func = trainer._neg_sample_batch_eval
    trainer.tot_item_num = eval_data._dataset.item_num
    return eval_func


@torch.no_grad()
def _collect_ranking(trainer, eval_data):
    eval_func = _setup_eval(trainer, eval_data)
    user_field = trainer.config["USER_ID_FIELD"]
    item_field = trainer.config["ITEM_ID_FIELD"]
    max_k = max(trainer.config["topk"])
    is_full_sort = isinstance(eval_data, FullSortEvalDataLoader)
    all_users, all_topk, all_gt_u, all_gt_i = [], [], [], []
    user_offset = 0
    for batched_data in eval_data:
        interaction, scores, positive_u, positive_i = eval_func(batched_data)
        k = min(max_k, scores.shape[1])
        _, topk_idx = torch.topk(scores, k, dim=-1)  # (n_users_batch, k)
        n_users_batch = scores.shape[0]
        user_ids_raw = interaction[user_field].cpu().numpy()

        topk_np = topk_idx.cpu().numpy()
        if is_full_sort:
            # topk_np values are absolute item internal IDs.
            user_ids = user_ids_raw
        else:
            # Sampled eval (e.g. uni100): interaction has n_candidates rows per
            # user, so user_ids_raw is repeated n_cands times — deduplicate.
            n_cands = len(user_ids_raw) // n_users_batch
            user_ids = user_ids_raw[::n_cands]
            if scores.shape[1] == n_cands:
                # Model scored only the sampled candidates (FULL_SORT=False);
                # topk_np are indices 0..n_cands-1 — remap to absolute item IDs.
                item_ids_2d = (
                    interaction[item_field].cpu().numpy()
                    .reshape(n_users_batch, n_cands)
                )
                topk_np = item_ids_2d[np.arange(n_users_batch)[:, None], topk_np]
            # else: model scored all items internally (FULL_SORT=True used inside
            # _neg_sample_batch_eval); topk_np are already absolute item IDs.

        all_users.append(user_ids)
        all_topk.append(topk_np)
        all_gt_u.append(positive_u.cpu().numpy() + user_offset)
        all_gt_i.append(positive_i.cpu().numpy())
        user_offset += n_users_batch
    return {
        "type": "ranking",
        "users": np.concatenate(all_users),
        "topk":  np.concatenate(all_topk),
        "gt_u":  np.concatenate(all_gt_u),
        "gt_i":  np.concatenate(all_gt_i),
    }


@torch.no_grad()
def _collect_value(trainer, eval_data):
    eval_func = _setup_eval(trainer, eval_data)
    user_field  = trainer.config["USER_ID_FIELD"]
    item_field  = trainer.config["ITEM_ID_FIELD"]
    label_field = trainer.config["LABEL_FIELD"]
    all_users, all_items, all_scores, all_labels = [], [], [], []
    for batched_data in eval_data:
        interaction, scores, _, _ = eval_func(batched_data)
        all_users.append(interaction[user_field].cpu().numpy())
        all_items.append(interaction[item_field].cpu().numpy())
        all_scores.append(scores.cpu().numpy())
        all_labels.append(interaction[label_field].cpu().numpy())
    return {
        "type":   "value",
        "users":  np.concatenate(all_users),
        "items":  np.concatenate(all_items),
        "scores": np.concatenate(all_scores),
        "labels": np.concatenate(all_labels),
    }


def collect_predictions(trainer, eval_data):
    if trainer.config["eval_type"] == EvaluatorType.VALUE:
        return _collect_value(trainer, eval_data)
    return _collect_ranking(trainer, eval_data)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def build_pos_sets(gt_u, gt_i, n_users):
    pos_sets = [set() for _ in range(n_users)]
    for u_idx, item_id in zip(gt_u, gt_i):
        pos_sets[u_idx].add(int(item_id))
    return pos_sets


def compute_ranking_metrics(topk, pos_sets, k_list, metrics):
    metrics = [m.lower() for m in metrics]
    n_users = len(topk)
    max_k = max(k_list)
    results = {}
    hit_matrix = np.zeros((n_users, max_k), dtype=np.float32)
    pos_lens = np.array([len(s) for s in pos_sets], dtype=np.float32)
    for u, pos in enumerate(pos_sets):
        for j in range(min(max_k, topk.shape[1])):
            if int(topk[u, j]) in pos:
                hit_matrix[u, j] = 1.0
    for k in k_list:
        hits  = hit_matrix[:, :k]
        ranks = np.arange(1, k + 1, dtype=np.float32)
        if "hit" in metrics:
            results[f"hit@{k}"] = (hits.sum(axis=1) > 0).astype(np.float32)
        if "recall" in metrics:
            results[f"recall@{k}"] = hits.sum(axis=1) / np.where(pos_lens > 0, pos_lens, 1.0)
        if "precision" in metrics:
            results[f"precision@{k}"] = hits.sum(axis=1) / k
        if "ndcg" in metrics:
            dcg = (hits / np.log2(ranks + 1)).sum(axis=1)
            idcg_lens = np.minimum(pos_lens, k).astype(int)
            idcg = np.array(
                [sum(1.0 / np.log2(i + 2) for i in range(l)) if l > 0 else 1.0
                 for l in idcg_lens], dtype=np.float32)
            results[f"ndcg@{k}"] = np.where(pos_lens > 0, dcg / idcg, 0.0).astype(np.float32)
        if "mrr" in metrics:
            first_hit = np.argmax(hits, axis=1) + 1
            has_hit = hits.sum(axis=1) > 0
            results[f"mrr@{k}"] = np.where(has_hit, 1.0 / first_hit, 0.0).astype(np.float32)
        if "map" in metrics:
            cum_hits = np.cumsum(hits, axis=1)
            ap = (cum_hits / ranks * hits).sum(axis=1)
            denom = np.minimum(pos_lens, k)
            results[f"map@{k}"] = np.where(denom > 0, ap / denom, 0.0).astype(np.float32)
    return results


def _auc_per_user(y_true, y_score):
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    count = (pos[:, None] > neg[None, :]).sum()
    count += 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(count) / (len(pos) * len(neg))


def _logloss_per_user(y_true, y_score, eps=1e-7):
    y_score = np.clip(y_score, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_score) + (1 - y_true) * np.log(1 - y_score)))


def compute_value_metrics(users_int, items_int, scores, labels, metrics, k_list):
    m_lower = [m.lower() for m in metrics]
    value_metrics   = [m for m in m_lower if m in ("auc", "logloss")]
    ranking_metrics = [m for m in m_lower if m in
                       ("hit", "recall", "precision", "ndcg", "mrr", "map")]
    unique_users = np.unique(users_int)
    n = len(unique_users)
    out = {}
    if value_metrics:
        auc_vals = [] if "auc"     in value_metrics else None
        ll_vals  = [] if "logloss" in value_metrics else None
        for u in unique_users:
            mask = users_int == u
            yt = labels[mask].astype(float)
            ys = scores[mask].astype(float)
            if auc_vals is not None:
                auc_vals.append(_auc_per_user(yt, ys))
            if ll_vals is not None:
                ll_vals.append(_logloss_per_user(yt, ys))
        if auc_vals is not None:
            out["auc"]     = np.array(auc_vals, dtype=np.float32)
        if ll_vals is not None:
            out["logloss"] = np.array(ll_vals,  dtype=np.float32)
    if ranking_metrics and k_list:
        max_k = max(k_list)
        hit_matrix = np.zeros((n, max_k), dtype=np.float32)
        pos_lens   = np.zeros(n, dtype=np.float32)
        for idx, u in enumerate(unique_users):
            mask     = users_int == u
            u_scores = scores[mask].astype(float)
            u_labels = labels[mask].astype(float)
            ranked   = np.argsort(-u_scores)
            u_labels_ranked = u_labels[ranked]
            pos_lens[idx] = u_labels.sum()
            for j in range(min(max_k, len(u_labels_ranked))):
                hit_matrix[idx, j] = u_labels_ranked[j]
        for k in k_list:
            hits  = hit_matrix[:, :k]
            ranks = np.arange(1, k + 1, dtype=np.float32)
            if "hit" in ranking_metrics:
                out[f"hit@{k}"] = (hits.sum(axis=1) > 0).astype(np.float32)
            if "recall" in ranking_metrics:
                out[f"recall@{k}"] = hits.sum(axis=1) / np.where(pos_lens > 0, pos_lens, 1.0)
            if "precision" in ranking_metrics:
                out[f"precision@{k}"] = hits.sum(axis=1) / k
            if "ndcg" in ranking_metrics:
                dcg = (hits / np.log2(ranks + 1)).sum(axis=1)
                idcg_lens = np.minimum(pos_lens, k).astype(int)
                idcg = np.array(
                    [sum(1.0 / np.log2(i + 2) for i in range(l)) if l > 0 else 1.0
                     for l in idcg_lens], dtype=np.float32)
                out[f"ndcg@{k}"] = np.where(pos_lens > 0, dcg / idcg, 0.0).astype(np.float32)
            if "mrr" in ranking_metrics:
                first_hit = np.argmax(hits, axis=1) + 1
                has_hit   = hits.sum(axis=1) > 0
                out[f"mrr@{k}"] = np.where(has_hit, 1.0 / first_hit, 0.0).astype(np.float32)
            if "map" in ranking_metrics:
                cum_hits = np.cumsum(hits, axis=1)
                ap  = (cum_hits / ranks * hits).sum(axis=1)
                den = np.minimum(pos_lens, k)
                out[f"map@{k}"] = np.where(den > 0, ap / den, 0.0).astype(np.float32)
    return unique_users, out


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

_VALUE_EXTRA_RANKING = ["hit", "recall", "precision", "ndcg", "mrr"]


def _save_ranking(collected, id2user, id2item, out_dir, model_seed, run_name,
                  cfg_topk, cfg_metrics, ground_truth_saved, tag):
    users_int = collected["users"]
    topk_int  = collected["topk"]
    gt_u      = collected["gt_u"]
    gt_i      = collected["gt_i"]

    users_orig    = id2user[users_int]
    topk_orig     = id2item[topk_int]
    gt_users_orig = id2user[users_int[gt_u]]
    gt_items_orig = id2item[gt_i]

    if not ground_truth_saved:
        gt_file = "ground_truth_val.csv" if tag == "val_" else "ground_truth.csv"
        pd.DataFrame({"user_id": gt_users_orig, "item_id": gt_items_orig}).to_csv(
            os.path.join(out_dir, gt_file), index=False
        )

    max_k = topk_orig.shape[1]
    recs_df = pd.DataFrame(
        topk_orig, columns=[f"item_{r + 1}" for r in range(max_k)]
    )
    recs_df.insert(0, "user_id", users_orig)
    recs_df.to_csv(
        os.path.join(out_dir, f"recs_{tag}{run_name}_seed_{model_seed}.csv"), index=False
    )

    pos_sets   = build_pos_sets(gt_u, gt_i, len(users_int))
    per_user   = compute_ranking_metrics(topk_int, pos_sets, cfg_topk, cfg_metrics)
    metrics_df = pd.DataFrame(per_user)
    metrics_df.insert(0, "user_id", users_orig)
    metrics_df.to_csv(
        os.path.join(out_dir, f"metrics_{tag}{run_name}_seed_{model_seed}.csv"), index=False
    )


def _save_value(collected, id2user, id2item, out_dir, model_seed, run_name,
                cfg_metrics, cfg_topk, ground_truth_saved, tag):
    users_int = collected["users"]
    items_int = collected["items"]
    scores    = collected["scores"]
    labels    = collected["labels"]

    users_orig = id2user[users_int]
    items_orig = id2item[items_int]

    if not ground_truth_saved:
        gt_file = "ground_truth_val.csv" if tag == "val_" else "ground_truth.csv"
        pd.DataFrame(
            {"user_id": users_orig, "item_id": items_orig, "label": labels}
        ).to_csv(os.path.join(out_dir, gt_file), index=False)

    pd.DataFrame(
        {"user_id": users_orig, "item_id": items_orig,
         "score": scores, "label": labels}
    ).to_csv(
        os.path.join(out_dir, f"scores_{tag}{run_name}_seed_{model_seed}.csv"), index=False
    )

    all_metrics = list(cfg_metrics) + [
        m for m in _VALUE_EXTRA_RANKING if m not in cfg_metrics
    ]
    unique_users_int, per_user = compute_value_metrics(
        users_int, items_int, scores, labels, all_metrics, cfg_topk
    )
    metrics_df = pd.DataFrame(per_user)
    metrics_df.insert(0, "user_id", id2user[unique_users_int])
    metrics_df.to_csv(
        os.path.join(out_dir, f"metrics_{tag}{run_name}_seed_{model_seed}.csv"), index=False
    )


def _save_split(collected, id2user, id2item, out_dir, model_seed, run_name,
                cfg_topk, cfg_metrics, ground_truth_saved, tag):
    if collected["type"] == "ranking":
        _save_ranking(collected, id2user, id2item, out_dir, model_seed, run_name,
                      cfg_topk, cfg_metrics, ground_truth_saved, tag)
    else:
        _save_value(collected, id2user, id2item, out_dir, model_seed, run_name,
                    cfg_metrics, cfg_topk, ground_truth_saved, tag)


# ---------------------------------------------------------------------------
# Main run logic
# ---------------------------------------------------------------------------

def run(model, dataset, config_file_list, config_dict, dataset_seed, model_seeds,
        saved, out_dir, run_name):
    config = Config(
        model=model,
        dataset=dataset,
        config_file_list=config_file_list,
        config_dict=config_dict,
    )

    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)
    logger.info(set_color("dataset seed", "cyan") + f": {dataset_seed}")
    logger.info(set_color("model seeds ", "cyan") + f": {model_seeds}")
    logger.info(set_color("run name    ", "cyan") + f": {run_name}")

    if out_dir is None:
        out_dir = f"{config['model']}_{config['dataset']}"
    out_dir = os.path.join(out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    init_seed(dataset_seed, config["reproducibility"])
    dataset_obj = create_dataset(config)
    logger.info(dataset_obj)
    train_data, valid_data, test_data = data_preparation(config, dataset_obj)

    user_field = config["USER_ID_FIELD"]
    item_field = config["ITEM_ID_FIELD"]
    id2user = dataset_obj.field2id_token[user_field]
    id2item = dataset_obj.field2id_token[item_field]

    cfg_metrics = [m.lower() for m in config["metrics"]]
    cfg_topk    = sorted(config["topk"])

    device = config["device"]
    hw = {"hostname": socket.gethostname(), "cpu_count": os.cpu_count()}
    slurm_job = os.environ.get("SLURM_JOB_ID")
    if slurm_job:
        hw["slurm_job_id"] = slurm_job
    if device.type == "cuda":
        idx   = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        hw["gpu"]                  = props.name
        hw["gpu_memory_gb"]        = round(props.total_memory / 1024 ** 3, 1)
        hw["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    else:
        hw["gpu"] = "cpu"
    logger.info(set_color("hardware", "cyan") + f": {hw}")

    # Pre-seed from disk so a resume run never overwrites existing ground truths.
    ground_truth_saved     = os.path.exists(os.path.join(out_dir, "ground_truth.csv"))
    ground_truth_val_saved = os.path.exists(os.path.join(out_dir, "ground_truth_val.csv"))

    summary_path = os.path.join(out_dir, f"summary_{run_name}.jsonl")
    results = []

    for model_seed in model_seeds:
        metrics_path = os.path.join(out_dir, f"metrics_{run_name}_seed_{model_seed}.csv")
        if os.path.exists(metrics_path):
            logger.info(
                set_color("skip", "green")
                + f": seed {model_seed} already has results at {metrics_path}"
            )
            continue

        logger.info("\n" + "=" * 60)
        logger.info(set_color("model seed", "yellow") + f": {model_seed}")
        logger.info("=" * 60)

        record = {
            "run_name":     run_name,
            "dataset_seed": dataset_seed,
            "model_seed":   model_seed,
            **hw,
        }
        seed_start = time.time()

        try:
            init_seed(model_seed, config["reproducibility"])

            model_obj = get_model(config["model"])(config, train_data._dataset).to(
                config["device"]
            )
            logger.info(model_obj)

            transform = construct_transform(config)
            flops = get_flops(model_obj, dataset_obj, config["device"], logger, transform)
            logger.info(set_color("FLOPs", "blue") + f": {flops}")

            trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model_obj)

            if saved:
                # Give the checkpoint a descriptive name so parallel jobs and
                # retained checkpoints are unambiguous.
                ckpt_name = f"{model}_{dataset}_{run_name}_seed{model_seed}.pth"
                trainer.saved_model_file = os.path.join(
                    config["checkpoint_dir"], ckpt_name
                )

            best_valid_score, best_valid_result = trainer.fit(
                train_data, valid_data, saved=saved, show_progress=config["show_progress"]
            )
            test_result = trainer.evaluate(
                test_data, load_best_model=saved, show_progress=config["show_progress"]
            )

            environment_tb = get_environment(config)
            logger.info(
                "The running environment of this training is as follows:\n"
                + environment_tb.draw()
            )
            logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
            logger.info(set_color("test result", "yellow") + f": {test_result}")

            # Collect predictions for test and validation using the same model state.
            # trainer.evaluate already loaded the best checkpoint (if saved=True).
            test_collected = collect_predictions(trainer, test_data)
            val_collected  = collect_predictions(trainer, valid_data)

            if saved and os.path.exists(trainer.saved_model_file):
                os.remove(trainer.saved_model_file)

            _save_split(test_collected, id2user, id2item, out_dir, model_seed, run_name,
                        cfg_topk, cfg_metrics, ground_truth_saved, tag="")
            _save_split(val_collected,  id2user, id2item, out_dir, model_seed, run_name,
                        cfg_topk, cfg_metrics, ground_truth_val_saved, tag="val_")

            ground_truth_saved     = True
            ground_truth_val_saved = True

            record.update({
                "best_valid_score":  best_valid_score,
                "best_valid_result": best_valid_result,
                "test_result":       test_result,
                "elapsed_seconds":   round(time.time() - seed_start, 2),
            })
            logger.info(
                set_color("elapsed", "cyan")
                + f": {record['elapsed_seconds']}s"
            )

        except Exception as exc:
            elapsed = round(time.time() - seed_start, 2)
            tb = traceback.format_exc()
            logger.error(
                f"Seed {model_seed} FAILED after {elapsed}s:\n{tb}"
            )
            record.update({
                "error":           str(exc),
                "traceback":       tb,
                "elapsed_seconds": elapsed,
            })

        # Write immediately so partial runs are not lost.
        with open(summary_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        results.append(record)

    logger.info("\n" + "=" * 60)
    logger.info(set_color("Summary", "green"))
    logger.info("=" * 60)
    for r in results:
        logger.info(json.dumps(r, default=str))
    logger.info(f"Results saved to: {out_dir}/")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run RecBole experiments with a fixed dataset seed and multiple "
            "model seeds. Saves per-user metrics and predictions for both test "
            "and validation splits. Seeds with existing results are skipped."
        )
    )
    parser.add_argument("--config", nargs="+", default=None, metavar="FILE",
                        help="RecBole YAML config file(s)")
    parser.add_argument("--model",   default=None, help="Model name (e.g. BPR)")
    parser.add_argument("--dataset", default=None, help="Dataset name (e.g. ml-100k)")
    parser.add_argument(
        "--run-name", default=None, metavar="NAME",
        help="Label embedded in output filenames (default: stem of the --config file)",
    )
    parser.add_argument(
        "--dataset-seed", type=int, default=None,
        help="Seed for dataset creation/splitting (default: config's seed)",
    )
    parser.add_argument(
        "--model-seeds", type=int, nargs="+", required=True, metavar="SEED",
        help="Model-init seeds — one experiment per value",
    )
    parser.add_argument(
        "--out-dir", default=None, metavar="DIR",
        help="Output directory (default: {model}_{dataset}/)",
    )
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save model checkpoints")
    args = parser.parse_args()

    run_name = args.run_name
    if run_name is None:
        if args.config and len(args.config) == 1:
            run_name = Path(args.config[0]).stem
        else:
            parser.error("--run-name is required when --config is not a single file")

    dataset_seed = args.dataset_seed
    if dataset_seed is None:
        tmp = Config(
            model=args.model,
            dataset=args.dataset,
            config_file_list=args.config,
        )
        dataset_seed = tmp["seed"]

    run(
        model=args.model,
        dataset=args.dataset,
        config_file_list=args.config,
        config_dict=None,
        dataset_seed=dataset_seed,
        model_seeds=args.model_seeds,
        saved=not args.no_save,
        out_dir=args.out_dir,
        run_name=run_name,
    )


if __name__ == "__main__":
    main()
