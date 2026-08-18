# Transfer-rate metrics (proposal 3.3).
#   TransferRate(X->Y) = (Acc_cross - Acc_zeroshot) / (Acc_direct - Acc_zeroshot)
#   Asymmetry Delta    = TR(G->U) - TR(U->G)
# Concept-level bootstrap 95% CIs.
import numpy as np


def transfer_rate(acc_cross, acc_zero, acc_direct, eps=1e-6):
    denom = (acc_direct - acc_zero)
    if abs(denom) < eps:
        return float("nan")
    return (acc_cross - acc_zero) / denom


def bootstrap_ci(per_concept_values, n_boot=10000, alpha=0.05, seed=0):
    """95% CI of the mean over concepts via concept-level bootstrap resampling."""
    x = np.asarray([v for v in per_concept_values if v is not None and not np.isnan(v)], dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(x.mean()), float(lo), float(hi))


def transfer_rate_with_ci(cross_per_concept, zero_scalar, direct_scalar,
                          n_boot=10000, seed=0):
    """Per-concept TR (cross varies by concept; zero/direct are group scalars),
    then bootstrap CI over concepts."""
    tr = [transfer_rate(c, zero_scalar, direct_scalar) for c in cross_per_concept]
    mean, lo, hi = bootstrap_ci(tr, n_boot=n_boot, seed=seed)
    return {"tr_mean": mean, "tr_lo": lo, "tr_hi": hi, "tr_per_concept": tr}


def summarize_direction(cross_per_concept, zero_per_concept, direct_per_concept,
                        n_boot=10000, seed=0):
    """Full summary for one transfer direction, all inputs per-concept lists."""
    acc_cross, _, _ = bootstrap_ci(cross_per_concept, n_boot=n_boot, seed=seed)
    acc_zero, _, _ = bootstrap_ci(zero_per_concept, n_boot=n_boot, seed=seed)
    acc_direct, _, _ = bootstrap_ci(direct_per_concept, n_boot=n_boot, seed=seed)
    tr = [transfer_rate(c, z, d)
          for c, z, d in zip(cross_per_concept, zero_per_concept, direct_per_concept)]
    tr_mean, tr_lo, tr_hi = bootstrap_ci(tr, n_boot=n_boot, seed=seed)
    return {
        "acc_cross": acc_cross, "acc_zeroshot": acc_zero, "acc_direct": acc_direct,
        "tr_mean": tr_mean, "tr_lo": tr_lo, "tr_hi": tr_hi,
        "n_concepts": len([c for c in cross_per_concept if c is not None]),
    }
