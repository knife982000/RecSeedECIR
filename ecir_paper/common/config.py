#!/usr/bin/env python3
"""ecir_paper/common/config.py — loads ecir_paper/config.yaml (or an override such as
config_test.yaml) and resolves every relative path in it against the config file's OWN
directory, never the caller's cwd — see config.yaml's header comment. Single source of
truth for paths, coverage (model/dataset/protocol lists), metrics, and thresholds for every
script under ecir_paper/{rq1_generality,rq2_mechanism,rq3_distribution}/scripts/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"

# paths.* entries that name a filesystem location and must be resolved to an
# absolute Path relative to the config file's directory.
_PATH_KEYS = {
    "repo_root", "results_dir", "dataset_dir", "user_groups_dir",
    "divergence_dir",
    "analysis_dir", "analysis_per_group_dir", "sim_analysis_dir", "cross_test_dir",
    "rq1_out_dir", "rq2_out_dir", "rq3_out_dir", "lib_dir",
}
# binaries.* entries that name a filesystem location (singularity_bin is a
# command name, not a path, and is deliberately excluded).
_BINARY_PATH_KEYS = {
    "canalyze_sh", "csim_analyze_sh", "c_analyze_bin",
    "csim_analysis_bin", "singularity_image",
}


class Config:
    """Attribute-style view of the parsed config.yaml, with every path already
    resolved to an absolute Path. `cfg.paths["results_dir"]` and
    `cfg.results_dir` are equivalent."""

    def __init__(self, raw: dict, config_path: Path):
        self.raw = raw
        self.config_path = config_path
        base = config_path.parent

        paths = dict(raw.get("paths", {}))
        for key in _PATH_KEYS:
            if key in paths:
                paths[key] = (base / paths[key]).resolve()
        self.paths = paths

        binaries = dict(raw.get("binaries", {}))
        for key in _BINARY_PATH_KEYS:
            if key in binaries:
                binaries[key] = (base / binaries[key]).resolve()
        self.binaries = binaries

        self.coverage = raw.get("coverage", {})
        self.segments = raw.get("segments", {})
        self.metrics = raw.get("metrics", {})
        self.thresholds = raw.get("thresholds", {})
        self.k = raw.get("k")
        self.recompute = raw.get("recompute", {})
        self.runtime = raw.get("runtime", {})
        self.testing = raw.get("testing", {})

    def __getattr__(self, item):
        try:
            return self.paths[item]
        except KeyError:
            raise AttributeError(
                f"Config has no attribute or paths.* entry {item!r}") from None

    def out_dir(self, rq: str, *parts: str) -> Path:
        """rq: 'rq1', 'rq2', or 'rq3' -> cfg.paths[f'{rq}_out_dir'] / *parts."""
        return Path(self.paths[f"{rq}_out_dir"], *parts)

    def is_test_config(self) -> bool:
        return self.config_path.name == "config_test.yaml"


def load(config_path: Path | str | None = None) -> Config:
    path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Config(raw, path)


def group_name(model: str, dataset: str, protocol: str) -> str:
    return f"{model}_{dataset}_{protocol}"


def discover_groups(cfg: Config) -> list[tuple[str, str, str]]:
    """(model, dataset, protocol) triples from cfg.coverage that actually exist
    under cfg.results_dir, in coverage's own model x dataset order. Empty
    models/datasets in coverage means 'auto-discover every group present in
    results_dir for the configured protocol' (neither config.yaml nor
    config_test.yaml uses this today, both list coverage explicitly; kept so
    a future config with `models: []` behaves sensibly rather than silently
    processing zero groups)."""
    models = cfg.coverage.get("models") or []
    datasets = cfg.coverage.get("datasets") or []
    protocol = cfg.coverage["protocol"]
    results_dir = cfg.paths["results_dir"]

    if models and datasets:
        return [
            (model, dataset, protocol)
            for model in models
            for dataset in datasets
            if (results_dir / group_name(model, dataset, protocol)).is_dir()
        ]

    # auto-discover fallback
    suffix = f"_{protocol}"
    found = []
    for gdir in sorted(results_dir.iterdir()):
        if not gdir.is_dir() or not gdir.name.endswith(suffix):
            continue
        stem = gdir.name[: -len(suffix)]
        model, _, dataset = stem.partition("_")
        found.append((model, dataset, protocol))
    return found


def add_config_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--config", type=Path, default=None,
        help="path to config.yaml (default: ecir_paper/config.yaml; pass "
             "ecir_paper/config_test.yaml for a quick single-group dry run)")
