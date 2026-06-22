#!/usr/bin/env python3
"""
Generate one RecBole config file per (dataset × model × hyperparameter combination).

For every pair of dataset YAML (--dataset-conf) and model YAML (--model-hyper),
the Cartesian product of the hyperparameter search space is enumerated and each
point is written to --out/{model}_{dataset}/{run_name}.yaml.

The file stem is the --run-name to pass to run_seeds.py.

Usage:
    python gen_configs.py
    python gen_configs.py --dataset-conf dataset_conf --model-hyper model_hyper --out config
"""

import argparse
import itertools
import re
from pathlib import Path

import yaml


_ABBREV = {
    "embedding_size":    "emb",
    "mf_embedding_size": "mfemb",
    "hidden_size":       "hid",
    "latent_dimension":  "lat",
    "n_layers":          "l",
    "n_heads":           "h",
    "learning_rate":     "lr",
    "reg_weight":        "reg",
    "dropout_prob":      "drop",
    "mlp_hidden_size":   "mlp",
}


def _fmt(value) -> str:
    """Compact filesystem-safe string for a scalar or list hyperparameter value."""
    if isinstance(value, list):
        return "x".join(_fmt(v) for v in value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        s = f"{value:g}"
        s = re.sub(r"e-0*(\d+)", r"em\1", s)
        s = re.sub(r"e\+?0*(\d+)", r"ep\1", s)
        return s.replace(".", "p")
    return re.sub(r"[^\w]", "_", str(value))


def _run_name(keys: list, values: tuple) -> str:
    return "_".join(f"{_ABBREV.get(k, k)}{_fmt(v)}" for k, v in zip(keys, values))


def generate(dataset_conf_dir: Path, model_hyper_dir: Path, out_dir: Path) -> int:
    dataset_files = sorted(dataset_conf_dir.glob("*.yaml"))
    model_files   = sorted(model_hyper_dir.glob("*.yaml"))

    if not dataset_files:
        raise FileNotFoundError(f"No YAML files in {dataset_conf_dir}")
    if not model_files:
        raise FileNotFoundError(f"No YAML files in {model_hyper_dir}")

    total = 0
    for ds_file in dataset_files:
        ds_name = ds_file.stem
        ds_conf = yaml.safe_load(ds_file.read_text()) or {}

        for model_file in model_files:
            model_name = model_file.stem
            hyper      = yaml.safe_load(model_file.read_text()) or {}

            # Grid keys: lists → search dimensions included in run name.
            # Fixed keys: scalars/None → written to config but not in run name.
            grid_keys  = [k for k, v in hyper.items() if isinstance(v, list)]
            fixed_vals = {k: v for k, v in hyper.items() if not isinstance(v, list)}
            grids      = [hyper[k] for k in grid_keys]

            sub_dir = out_dir / f"{model_name}_{ds_name}"
            sub_dir.mkdir(parents=True, exist_ok=True)

            n = 0
            for combo in itertools.product(*grids):
                name = _run_name(grid_keys, combo)
                cfg  = {**ds_conf, **fixed_vals, **dict(zip(grid_keys, combo))}
                (sub_dir / f"{name}.yaml").write_text(
                    yaml.dump(cfg, default_flow_style=False, sort_keys=False)
                )
                n += 1

            print(f"  {model_name} × {ds_name}: {n} configs → {sub_dir}/")
            total += n

    return total


def main():
    parser = argparse.ArgumentParser(
        description="Generate one config file per dataset × model × hyperparameter combination."
    )
    parser.add_argument(
        "--dataset-conf", default="dataset_conf", metavar="DIR",
        help="Directory of dataset YAML files (default: dataset_conf)",
    )
    parser.add_argument(
        "--model-hyper", default="model_hyper", metavar="DIR",
        help="Directory of model hyperparameter YAML files (default: model_hyper)",
    )
    parser.add_argument(
        "--out", default="config", metavar="DIR",
        help="Output root directory (default: config)",
    )
    args = parser.parse_args()

    print(f"Generating configs: {args.dataset_conf} × {args.model_hyper} → {args.out}/")
    n = generate(Path(args.dataset_conf), Path(args.model_hyper), Path(args.out))
    print(f"\nTotal: {n} config files")


if __name__ == "__main__":
    main()
