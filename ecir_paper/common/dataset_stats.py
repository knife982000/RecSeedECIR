#!/usr/bin/env python3
"""ecir_paper/common/dataset_stats.py — shared raw-.inter parsing helpers for
ecir_paper/rq1_generality/scripts/{01,02,07}_*.py.

The repo root has no standalone sparsity.py / user_item_popularity.py module
in THIS repo (they exist only in a separate, non-git sibling checkout used
for earlier exploration) — this module is the from-scratch, repo-local
replacement, not an import of either. Kept in common/ rather than duplicated
per-script since 01/02/07 all need the same "detect the user/item column and
parse dataset/{ds}/{ds}.inter" primitive.

Requires pandas/numpy/scipy — call pyenv.ensure(...) before importing this
module, same convention as every other ecir_paper/ script.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_LABELS = {
    "Amazon-All-Beauty": "Amazon",
    "ml-1m": "ML-1M",
    "ml-20m": "ML-20M",
    "steam-merged": "Steam",
    "gowalla-merged": "Gowalla",
}


def detect_column(header: list, keywords: tuple) -> str | None:
    for c in header:
        if c.endswith(":token") and any(k in c for k in keywords):
            return c
    return None


def _user_item_columns(inter: Path) -> tuple[str, str]:
    header = open(inter).readline().rstrip("\n").split("\t")
    user_col = detect_column(header, ("user",))
    item_col = detect_column(header, ("item", "product"))
    if user_col is None or item_col is None:
        raise ValueError(f"{inter}: could not detect user/item columns in {header}")
    return user_col, item_col


def load_counts(dataset_dir: Path, dataset: str) -> tuple:
    """-> (user_counts, item_counts), unsorted interaction counts per id."""
    inter = dataset_dir / dataset / f"{dataset}.inter"
    user_col, item_col = _user_item_columns(inter)
    df = pd.read_csv(inter, sep="\t", usecols=[user_col, item_col], dtype=str)
    return (df[user_col].value_counts().to_numpy(),
            df[item_col].value_counts().to_numpy())


def load_sparsity_inputs(dataset_dir: Path, dataset: str) -> tuple:
    """-> (n_users, n_items, n_rows, n_unique_pairs, max_user_interactions,
    max_item_interactions). The last two are the raw per-id interaction count of
    the single most-active user / most-popular item (not the count after
    dropping duplicate (user, item) pairs) -- computed from the same parsed
    dataframe rather than a second .inter parse via load_counts(), to avoid
    reading a potentially large file twice for one script."""
    inter = dataset_dir / dataset / f"{dataset}.inter"
    user_col, item_col = _user_item_columns(inter)
    df = pd.read_csv(inter, sep="\t", usecols=[user_col, item_col], dtype=str)
    n_rows = len(df)
    user_vc = df[user_col].value_counts()
    item_vc = df[item_col].value_counts()
    n_unique_pairs = len(df.drop_duplicates([user_col, item_col]))
    return (len(user_vc), len(item_vc), n_rows, n_unique_pairs,
            int(user_vc.max()), int(item_vc.max()))


def decimal_ratio(numerator: int, denominator: int, decimals: int) -> Decimal:
    getcontext().prec = decimals + 30
    return Decimal(numerator) / Decimal(denominator)


def two_proportion_ztest(x1: int, n1: int, x2: int, n2: int) -> tuple:
    """Two-sided two-proportion z-test, pooled variance, normal approximation.

    scipy is imported lazily here (not at module level) so that 02/07's
    load_counts()/DATASET_LABELS-only use of this module -- pyenv.ensure()'d
    with numpy/pandas/matplotlib but not scipy -- never needs it importable."""
    from scipy import stats as sp_stats
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return np.nan, np.nan
    z = (p1 - p2) / se
    p = 2 * sp_stats.norm.sf(abs(z))
    return float(z), float(p)
