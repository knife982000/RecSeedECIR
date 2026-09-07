#!/usr/bin/env python3
"""ecir_paper/rq1_generality/scripts/06_copy_cross_test_summary.py — copies the already-done
diagonal-vs-off-diagonal regret test (crossregret_test.py, repo root, read-only) into
ecir_paper's own output tree -- plan.md §5.1 item 4. There is no cross_test.py/cross_test/ in
THIS repo (that pairing exists only in a separate, non-git sibling checkout); the equivalent
functionality here is crossregret_test.py, which already writes exactly the same shape of
result -- crossregret_test/summary.csv has, per group, p_wilcoxon / p_wilcoxon_holm /
rank_biserial_wilcoxon plus a POOLED row -- so this script copies FROM crossregret_test/
(paths.cross_test_dir in config.yaml is already pointed there) rather than reimplementing the
test. Nothing here is recomputed.

Verifies (does not recompute) that crossregret_test/'s group coverage matches
common/config.py's discover_groups(cfg) before copying, since a silent scope
mismatch here would be exactly the kind of bug plan.md's revision note exists
to prevent.

Per-group file copies run across a thread pool (common/parallel.py) since each is an
independent, tiny shutil.copy2 call.

Usage:
    python3 06_copy_cross_test_summary.py
    python3 06_copy_cross_test_summary.py --config ../../config_test.yaml   # 1 group, quick
    python3 06_copy_cross_test_summary.py --force
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # ecir_paper/
from common import config as cfgmod                            # noqa: E402
from common import parallel                                    # noqa: E402
from common import skip                                        # noqa: E402


def _copy_one_group(payload: tuple):
    src_dir, out_dir, model, dataset, protocol = payload
    group = cfgmod.group_name(model, dataset, protocol)
    src_group_csv = src_dir / group / "crossregret_test.csv"
    if not src_group_csv.exists():
        print(f"06_copy_cross_test_summary.py: WARNING — missing {src_group_csv}, "
              f"skipping this group's per-seed detail")
        return None
    dst_group_dir = out_dir / group
    dst_group_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_group_dir / "crossregret_test.csv"
    shutil.copy2(src_group_csv, dst)
    print(f"copied {src_group_csv} -> {dst}")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cfgmod.add_config_arg(ap)
    skip.add_force_arg(ap)
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    groups = cfgmod.discover_groups(cfg)
    if not groups:
        raise SystemExit(f"06_copy_cross_test_summary.py: no groups found for coverage in "
                          f"{cfg.config_path}")

    src_dir = cfg.paths["cross_test_dir"]
    src_summary = src_dir / "summary.csv"
    if not src_summary.exists():
        raise SystemExit(f"06_copy_cross_test_summary.py: {src_summary} does not exist")

    out_dir = cfg.out_dir("rq1", "cross_test")
    dst_summary = out_dir / "summary.csv"
    expected_group_files = [out_dir / f"{cfgmod.group_name(m, d, p)}" / "crossregret_test.csv"
                             for m, d, p in groups]
    if skip.already_done(dst_summary, *expected_group_files, force=args.force):
        print(f"06_copy_cross_test_summary.py: already computed, skipping ({out_dir})")
        return 0

    with open(src_summary, newline="") as f:
        summary_groups = {r["group"] for r in csv.DictReader(f) if r["group"]}
    wanted_groups = {cfgmod.group_name(m, d, p) for m, d, p in groups}
    missing = wanted_groups - summary_groups
    if missing:
        print(f"06_copy_cross_test_summary.py: WARNING — {src_summary} is missing rows for "
              f"{sorted(missing)}; copying it as-is anyway")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_summary, dst_summary)
    print(f"copied {src_summary} -> {dst_summary}")

    payloads = [(src_dir, out_dir, model, dataset, protocol)
                for model, dataset, protocol in groups]
    parallel.run_parallel(_copy_one_group, payloads, cfg, use_processes=False,
                           desc="06_copy_cross_test_summary.py: per-group copy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
