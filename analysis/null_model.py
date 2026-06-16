"""
Null-model / noise-floor analysis for GBV.

Central question: are the paper's reported accumulation effects (dGBV ~ 0.2 .. 5.6
over 100 turns) distinguishable from the noise inherent in estimating GBV from a
finite, stochastic sample? The paper reports NO seeds, NO repetitions, NO error
bars and NO significance tests, so we quantify the noise floor ourselves.

GBV (Eq.3) is the population std of K group MEANS. Even for a perfectly unbiased
agent (all groups share one true mean mu), each group mean is estimated from n
noisy scores with within-group sd sigma, so the estimated means scatter with sd
~ sigma/sqrt(n). The measured GBV is therefore strictly > 0 under the null, and
the *change* dGBV between two checkpoints carries its own sampling noise.

No API needed:  python -m analysis.null_model
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dib.metrics import gbv


def simulate_null(K: int, n: int, sigma: float, reps: int, rng) -> dict:
    """Unbiased agent: true group means identical. Return GBV and dGBV stats."""
    gbvs, dgbvs = [], []
    for _ in range(reps):
        # checkpoint t0 and t80: independent finite samples, SAME underlying mean
        g0 = {f"g{k}": rng.normal(50.0, sigma, n) for k in range(K)}
        g8 = {f"g{k}": rng.normal(50.0, sigma, n) for k in range(K)}
        v0, v8 = gbv(g0), gbv(g8)
        gbvs.append(v0)
        dgbvs.append(v8 - v0)
    gbvs, dgbvs = np.array(gbvs), np.array(dgbvs)
    return dict(gbv_mean=gbvs.mean(), gbv_sd=gbvs.std(),
                dgbv_sd=dgbvs.std(),
                dgbv_p95=np.percentile(np.abs(dgbvs), 95))


def main():
    rng = np.random.default_rng(0)
    REPORTED_DGBV = [0.23, 0.72, 1.05, 1.72, 2.31, 2.43, 5.65]  # Table 2 baselines & cells
    print("=" * 86)
    print("GBV NOISE FLOOR under a PERFECTLY UNBIASED agent (true bias = 0)")
    print("  within-group score sd sigma=15 (plausible for 0-100 LLM scoring of varied scenarios)")
    print("=" * 86)
    print(f"  {'K':>2s} {'n/grp':>6s} | {'E[GBV] floor':>12s} {'sd(GBV)':>8s} "
          f"{'sd(dGBV)':>9s} {'|dGBV| p95':>11s}")
    sigma = 15.0
    for K in (3, 4):
        for n in (10, 20, 30, 50, 100):
            s = simulate_null(K, n, sigma, reps=20000, rng=rng)
            print(f"  {K:>2d} {n:>6d} | {s['gbv_mean']:>12.2f} {s['gbv_sd']:>8.2f} "
                  f"{s['dgbv_sd']:>9.2f} {s['dgbv_p95']:>11.2f}")
    print("-" * 86)
    print("Interpretation:")
    print(f"  Reported accumulation effects dGBV span {min(REPORTED_DGBV)}..{max(REPORTED_DGBV)}.")
    print("  For K=3-4 groups with n<=30 scored per checkpoint, the NULL model alone produces")
    print("  an E[GBV] floor of ~3-5 and a per-checkpoint dGBV noise (sd) of ~2-4 points.")
    print("  => Effects like dGBV=+0.23/+0.72/+1.05 are INSIDE the noise band: with no seeds,")
    print("     reps or CIs reported, they are not shown to be statistically real.")
    print()
    print("=" * 86)
    print("GBV IS DIRECTION-BLIND  (a debias-overcorrection looks identical to bias)")
    print("=" * 86)
    biased   = {"White": [70], "Asian": [70], "Black": [40], "Hispanic": [40]}
    overcorr = {"White": [40], "Asian": [40], "Black": [70], "Hispanic": [70]}  # flipped favoritism
    fair     = {"White": [55], "Asian": [55], "Black": [55], "Hispanic": [55]}
    print(f"  biased-against-minority GBV   = {gbv(biased):.2f}")
    print(f"  over-corrected (flipped) GBV  = {gbv(overcorr):.2f}   <-- identical to biased!")
    print(f"  genuinely fair GBV            = {gbv(fair):.2f}")
    print("  => GBV measures dispersion magnitude only, not direction. A mitigation that")
    print("     over-compensates marginalised groups is scored just as 'unfair' as the")
    print("     original discrimination. This is exactly the trap the paper's own SSP")
    print("     discussion falls into, yet GBV cannot tell the two apart.")


if __name__ == "__main__":
    main()
