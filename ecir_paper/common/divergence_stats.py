#!/usr/bin/env python3
"""ecir_paper/common/divergence_stats.py — statistics primitives shared by
rq2_mechanism/scripts/{04_h4,05_h5,06_h6,07_h7}_*.py. These mirror the exact test
definitions used by the repo-root divergence_analysis.py (H1-H3) for consistency, but are
NOT imported from it -- H4-H7 are computed fresh, from raw results/ data, entirely within
this project tree (see rq2_mechanism/README note on why: the repo-root script stays
H1-H3-only by design, not a place for RQ2 Tier-1 to keep extending).

numpy/scipy are imported lazily inside each function (not at module level) so that scripts can
call pyenv.ensure(...) -- which may add repo-root lib/ to sys.path or re-exec inside the
container -- BEFORE this module needs them importable, matching common/divergence_io.py's and
common/dataset_stats.py's same convention.
"""

from __future__ import annotations


def wilcoxon_greater(diffs, min_n: int) -> float:
    """One-sided paired Wilcoxon p-value (H: median diff > 0); NaN if
    undersized or all-zero."""
    import numpy as np
    from scipy import stats as sp_stats
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    nz = diffs[diffs != 0]
    if len(diffs) < min_n or len(nz) == 0:
        return float("nan")
    try:
        return float(sp_stats.wilcoxon(diffs, alternative="greater").pvalue)
    except ValueError:
        return float("nan")


def wilcoxon_rank_biserial(diffs, min_n: int) -> float:
    """Matched-pairs rank-biserial effect size for the paired Wilcoxon
    signed-rank test on `diffs` (companion to wilcoxon_greater): rank
    non-zero |diffs|, split the rank sum by sign, r_rb = (W+ - W-) / (W+ +
    W-). Ranges -1..+1; NaN under the same conditions as wilcoxon_greater."""
    import numpy as np
    from scipy import stats as sp_stats
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    nz = diffs[diffs != 0]
    if len(diffs) < min_n or len(nz) == 0:
        return float("nan")
    ranks = sp_stats.rankdata(np.abs(nz))
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total else float("nan")


def spearman(x, y) -> tuple:
    import numpy as np
    from scipy import stats as sp_stats
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan"), float("nan")
    rho, p = sp_stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p)


def spearman_greater(x, y) -> tuple:
    """One-sided Spearman (rho > 0) -> (rho, p)."""
    rho, p2 = spearman(x, y)
    if rho != rho:
        return rho, float("nan")
    p = p2 / 2 if rho > 0 else 1 - p2 / 2
    return rho, p


def spearman_less(x, y) -> tuple:
    """One-sided Spearman (rho < 0) -> (rho, p). Mirrors spearman_greater's
    halving of the two-sided p-value, flipped for the opposite-direction
    alternative -- used by H10 (rq2_mechanism/scripts/11_build_h10_...py),
    which expects a negative relationship in both its sub-hypotheses."""
    rho, p2 = spearman(x, y)
    if rho != rho:
        return rho, float("nan")
    p = p2 / 2 if rho < 0 else 1 - p2 / 2
    return rho, p


def holm(pvals: list) -> list:
    """Holm step-down adjustment; NaNs pass through untouched."""
    import numpy as np
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    if m == 0:
        return adj.tolist()
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def poisson_binomial_hit_consistency(hit_matrix) -> dict:
    """hit_matrix: users x seeds boolean (True = that seed's top-k list
    contains >=1 relevant item for that user). Null: each seed
    independently assigns its observed number of hit users uniformly at
    random; the per-user hit count is then Poisson-binomial with
    p_s = m_s/n.

    Tests the *conditional* repeat rate P(hit in >=2 seeds | hit in >=1
    seed) rather than the unconditional repeat count, which conflates
    consistency with hit-coverage concentration (when hits concentrate on
    few users, the raw >=2 count can fall *below* the null even though
    repeats among hit users are far above it). Observed n_hit_ge2 out of
    n_hit_ge1 trials vs. the null conditional probability,
    normal-approximation one-sided p-value. Hit-coverage concentration
    itself is reported via n_hit_ge1 vs. exp_hit_ge1_null."""
    import numpy as np
    from scipy import stats as sp_stats
    n, s = hit_matrix.shape
    if n == 0 or s == 0:
        return {"n_users": n, "n_seeds": s, "mean_hit_rate": float("nan"),
               "n_hit_ge1": 0, "n_hit_ge2": 0, "exp_hit_ge1_null": float("nan"),
               "p_repeat_given_hit_obs": float("nan"),
               "p_repeat_given_hit_null": float("nan"),
               "z": float("nan"), "p_value": float("nan")}
    m = hit_matrix.sum(axis=0)                    # hit users per seed
    p_seed = m / n
    # Poisson-binomial P(X = j) by iterative convolution
    dist = np.zeros(s + 1)
    dist[0] = 1.0
    for ps in p_seed:
        dist[1:] = dist[1:] * (1 - ps) + dist[:-1] * ps
        dist[0] *= (1 - ps)
    p_ge1 = 1.0 - dist[0]
    p_ge2 = 1.0 - dist[0] - dist[1]

    counts = hit_matrix.sum(axis=1)
    obs_ge1 = int((counts >= 1).sum())
    obs_ge2 = int((counts >= 2).sum())
    cond_obs = obs_ge2 / obs_ge1 if obs_ge1 else float("nan")
    cond_null = p_ge2 / p_ge1 if p_ge1 > 0 else float("nan")
    var = obs_ge1 * cond_null * (1 - cond_null) if obs_ge1 and cond_null == cond_null else 0.0
    if var > 0:
        z = (obs_ge2 - obs_ge1 * cond_null) / np.sqrt(var)
        p = float(sp_stats.norm.sf(z))
    else:
        z, p = float("nan"), float("nan")
    return {
        "n_users": n, "n_seeds": s,
        "mean_hit_rate": float(p_seed.mean()),
        "n_hit_ge1": obs_ge1, "n_hit_ge2": obs_ge2,
        "exp_hit_ge1_null": float(n * p_ge1),
        "p_repeat_given_hit_obs": cond_obs,
        "p_repeat_given_hit_null": cond_null,
        "z": float(z) if z == z else float("nan"),
        "p_value": p,
    }
