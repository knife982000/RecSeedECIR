#!/usr/bin/env python3
"""ecir_paper/common/divergence_io.py — raw results/ loading primitives shared by
rq2_mechanism/scripts/{04_h4,05_h5,06_h6,07_h7,08_h8,09_h9}_*.py. H4-H9 (rank persistence,
hit consistency, user-trait stability, performance-vs-stability, item-audience stability,
user-itemset stability) read results/{group}/{config}/recs_*.csv, ground_truth.csv, and
summary_*.jsonl directly -- unlike H1-H3 (repo-root divergence_analysis.py) there is no
precomputed CSV for any of these anywhere in the repo, so this module is the from-scratch
loading layer, not an import of the repo-root script's own (differently-scoped) loaders.
load_item_popularity()/load_user_activity() (used by 08/09) similarly reimplement, rather
than import, divergence_analysis.py's load_popularity()/load_user_counts().
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# pandas is imported lazily inside load_recs()/load_ground_truth() (not at
# module level) so that scripts can call pyenv.ensure(...) -- which may add
# repo-root lib/ to sys.path or re-exec inside the container -- BEFORE this
# module needs pandas importable, matching common/dataset_stats.py's same
# convention for scipy.


def discover_configs(group_dir: Path) -> list:
    return sorted(d.name for d in group_dir.iterdir()
                 if d.is_dir() and any(d.glob("recs_*.csv")))


def find_seed_files(config_dir: Path, config: str) -> dict:
    """{seed_int: Path} for the test-split recs files of this config."""
    seeds = {}
    for f in sorted(config_dir.glob(f"recs_{config}_seed_*.csv")):
        m = re.search(r"_seed_(\d+)\.csv$", f.name)
        if m:
            seeds[int(m.group(1))] = f
    return seeds


def load_recs(path: Path, k: int) -> dict:
    """recs CSV -> {user_id: (item_1, ..., item_k)}."""
    import pandas as pd
    df = pd.read_csv(path, dtype=str)
    item_cols = [c for c in df.columns if c != "user_id"][:k]
    users = df["user_id"].to_numpy()
    items = df[item_cols].to_numpy()
    return {u: tuple(x for x in row if not pd.isna(x))
            for u, row in zip(users, items)}


def common_users(seed_recs: dict) -> set:
    seeds = sorted(seed_recs)
    common = set(seed_recs[seeds[0]])
    for s in seeds[1:]:
        common &= set(seed_recs[s])
    return common


def load_ground_truth(path: Path) -> dict:
    """ground_truth.csv -> {user_id: set(relevant item_ids)}."""
    if not path.exists():
        return {}
    import pandas as pd
    from collections import defaultdict
    df = pd.read_csv(path, dtype=str)
    gt = defaultdict(set)
    for u, i in zip(df["user_id"], df["item_id"]):
        gt[u].add(i)
    return gt


def load_user_groups(user_groups_dir: Path, dataset: str, protocol: str, segments: dict):
    """-> ({uid: segment_slug}, {uid: profile_size}, {uid: popular_ratio}), or
    (None, None, None) if the classification file doesn't exist. `segments`
    is config.yaml's slug->JSON-label mapping (see config.yaml's own
    comment on it) -- used here to translate the JSON's "group" field
    ("Niche") back to the slug ("niche") this project's scripts key on."""
    f = user_groups_dir / f"{dataset}_{protocol}.json"
    if not f.exists():
        return None, None, None
    label_to_slug = {v: k for k, v in segments.items()}
    users = json.load(open(f))["users"]
    grp = {u: label_to_slug.get(v["group"]) for u, v in users.items()}
    psz = {u: v["profile_size"] for u, v in users.items()}
    pr = {u: v["popular_ratio"] for u, v in users.items()}
    return grp, psz, pr


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _token_column(inter: Path, keywords: tuple) -> str | None:
    header = open(inter).readline().rstrip("\n").split("\t")
    candidates = [c for c in header if c.endswith(":token") and any(k in c for k in keywords)]
    return candidates[0] if candidates else None


def load_item_popularity(dataset_dir: Path, dataset: str) -> dict:
    """item_id -> training-interaction count, from the raw .inter file (full-data
    proxy; the exact train split isn't reproducible here, but popularity ranks are
    insensitive to removing the 20% val+test tail -- same convention as repo-root
    divergence_analysis.py's load_popularity(), reimplemented here rather than
    imported, matching this module's own not-importing-from-divergence_analysis.py
    convention, see this file's docstring)."""
    import pandas as pd
    inter = dataset_dir / dataset / f"{dataset}.inter"
    if not inter.exists():
        return {}
    col = _token_column(inter, ("item", "product"))
    if col is None:
        return {}
    df = pd.read_csv(inter, sep="\t", usecols=[col], dtype=str)
    return df[col].value_counts().to_dict()


def load_user_activity(dataset_dir: Path, dataset: str) -> dict:
    """user_id -> training-interaction count, from the raw .inter file. Same
    convention as load_item_popularity() above, user-side (mirrors repo-root
    divergence_analysis.py's load_user_counts())."""
    import pandas as pd
    inter = dataset_dir / dataset / f"{dataset}.inter"
    if not inter.exists():
        return {}
    col = _token_column(inter, ("user",))
    if col is None:
        return {}
    df = pd.read_csv(inter, sep="\t", usecols=[col], dtype=str)
    return df[col].value_counts().to_dict()


def config_mean_metric(config_dir: Path, config: str, metric: str) -> float:
    """Mean test `metric` across this config's seeds, from summary_*.jsonl
    (the same file run_seeds.py appends one JSON record per seed to)."""
    import numpy as np
    f = config_dir / f"summary_{config}.jsonl"
    if not f.exists():
        return float("nan")
    vals = []
    for line in open(f):
        line = line.strip()
        if not line:
            continue
        j = json.loads(line)
        v = j.get("test_result", {}).get(metric)
        if v is not None:
            vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")
