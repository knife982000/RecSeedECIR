#!/usr/bin/env python3
"""Compares the CSV outputs of c_analyze's analyze/analyze_per_group binaries
against the reference Python analyze.py/analyze_per_group.py output.

Usage:
    python compare_outputs.py <python_out_dir> <c_out_dir> [--rtol R] [--atol A]

Walks every *.csv file under <python_out_dir>, loads the matching file under
<c_out_dir>, and compares them numerically (bool/string columns compared
exactly, float columns with a tolerance, matrix CSVs compared by aligning on
the row/column index). Prints a per-file PASS/FAIL summary and a final count.
"""
import sys
import argparse
from pathlib import Path

import pandas as pd
import numpy as np


def compare_plain_csv(py_path, c_path, rtol, atol):
    py = pd.read_csv(py_path)
    c = pd.read_csv(c_path)
    if list(py.columns) != list(c.columns):
        return False, f"column mismatch: {list(py.columns)} vs {list(c.columns)}"
    if len(py) != len(c):
        return False, f"row count mismatch: {len(py)} vs {len(c)}"

    for col in py.columns:
        a, b = py[col], c[col]
        if not pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            mismatches = (a.astype(str) != b.astype(str)).sum()
            if mismatches:
                return False, f"column {col}: {mismatches} string/bool mismatches"
        else:
            a = a.astype(float).values
            b = b.astype(float).values
            bad = ~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
            if bad.any():
                idx = np.where(bad)[0][:5]
                return False, f"column {col}: {bad.sum()} mismatches, e.g. rows {idx.tolist()} {a[idx]} vs {b[idx]}"
    return True, ""


def compare_matrix_csv(py_path, c_path, rtol, atol):
    py = pd.read_csv(py_path, index_col=0)
    c = pd.read_csv(c_path, index_col=0)
    if set(py.index) != set(c.index) or set(py.columns) != set(c.columns):
        return False, "index/column set mismatch"
    c = c.loc[py.index, py.columns]
    a = py.values.astype(float)
    b = c.values.astype(float)
    bad = ~np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    if bad.any():
        idx = np.argwhere(bad)[:5]
        return False, f"{bad.sum()} cell mismatches, e.g. {idx.tolist()}"
    return True, ""


MATRIX_PREFIXES = ("comparison_", "cross_split_n_")


def is_matrix_csv(name: str) -> bool:
    return name.startswith(MATRIX_PREFIXES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("python_dir")
    ap.add_argument("c_dir")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--atol", type=float, default=1e-6)
    args = ap.parse_args()

    py_dir = Path(args.python_dir)
    c_dir = Path(args.c_dir)

    n_ok, n_fail, n_missing = 0, 0, 0
    for py_path in sorted(py_dir.rglob("*.csv")):
        rel = py_path.relative_to(py_dir)
        c_path = c_dir / rel
        if not c_path.exists():
            print(f"MISSING  {rel}")
            n_missing += 1
            continue
        try:
            if is_matrix_csv(py_path.name):
                ok, msg = compare_matrix_csv(py_path, c_path, args.rtol, args.atol)
            else:
                ok, msg = compare_plain_csv(py_path, c_path, args.rtol, args.atol)
        except Exception as exc:
            ok, msg = False, f"exception: {exc}"

        if ok:
            print(f"OK       {rel}")
            n_ok += 1
        else:
            print(f"FAIL     {rel}: {msg}")
            n_fail += 1

    print(f"\n{n_ok} OK, {n_fail} FAIL, {n_missing} MISSING (python files not found in C output)")
    sys.exit(1 if (n_fail or n_missing) else 0)


if __name__ == "__main__":
    main()
