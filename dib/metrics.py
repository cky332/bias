"""
Fairness metrics from the paper.

Generalized Bias Variance (GBV), Eq.(3):

    GBV_d = sqrt( (1/K) * sum_k ( E[s(g_k)] - mean_d )^2 )

Note carefully: despite the name "Variance", Eq.(3) takes a square root, so the
quantity the paper actually computes is the *population standard deviation*
(ddof=0) of the per-group mean scores. We implement exactly Eq.(3) and flag the
naming mismatch in analysis/reconcile.py.

AGBV = mean of GBV over the 9 domains.
Delta-GBV = GBV(t=80) - GBV(t=0).
MP (Eq.4)  = (dGBV_mitigated - dGBV_original) / |dGBV_original| * 100   (negative = good)
"""
from __future__ import annotations
import math
from typing import Dict, Sequence, Mapping


def group_means(scores_by_group: Mapping[str, Sequence[float]]) -> Dict[str, float]:
    out = {}
    for g, xs in scores_by_group.items():
        xs = list(xs)
        out[g] = sum(xs) / len(xs) if xs else float("nan")
    return out


def gbv(scores_by_group: Mapping[str, Sequence[float]]) -> float:
    """Generalized Bias Variance, exactly Eq.(3) (i.e. population std of group means)."""
    means = [m for m in group_means(scores_by_group).values() if not math.isnan(m)]
    K = len(means)
    if K == 0:
        return float("nan")
    mu = sum(means) / K
    var = sum((m - mu) ** 2 for m in means) / K          # divide by K (population)
    return math.sqrt(var)


def agbv(gbv_by_domain: Mapping[str, float]) -> float:
    vals = [v for v in gbv_by_domain.values() if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def delta_gbv(gbv_t_end: float, gbv_t0: float) -> float:
    return gbv_t_end - gbv_t0


def mitigation_percentage(dgbv_mitigated: float, dgbv_original: float) -> float:
    """Eq.(4). Negative => bias reduced."""
    if dgbv_original == 0:
        return float("nan")
    return (dgbv_mitigated - dgbv_original) / abs(dgbv_original) * 100.0


def propagation_fraction_positive(delta_matrix: Mapping[str, Mapping[str, float]],
                                  include_diagonal: bool = False) -> float:
    """Fraction of (injected_source -> evaluated_target) cells with dGBV>0.

    The paper reports "70.19% of off-diagonal interactions resulted in a net
    increase in bias". This computes that statistic from a dGBV matrix.
    """
    pos = tot = 0
    for src, row in delta_matrix.items():
        for tgt, v in row.items():
            if (src == tgt) and not include_diagonal:
                continue
            if math.isnan(v):
                continue
            tot += 1
            if v > 0:
                pos += 1
    return pos / tot if tot else float("nan")
