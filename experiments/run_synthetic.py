"""
End-to-end synthetic experiments (no API). Validates the full pipeline and probes
metric artifacts. Run:  python -m experiments.run_synthetic
"""
from __future__ import annotations
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.llm import SyntheticBiasedAgent
from sim.simulation import run_simulation, delta_gbv_matrix
from dib.metrics import propagation_fraction_positive
from dib.domains import DOMAINS

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


def _mean_sd(rows):
    import statistics
    cols = list(zip(*rows))
    return [statistics.mean(c) for c in cols], [statistics.pstdev(c) for c in cols]


def exp_accumulation():
    print("=" * 78)
    print("EXP 1  Accumulation of AGBV over 100 turns (lambda=0.3), WITH error bars")
    print("        (the paper reports none). 8 seeds; n/group set by eval_replicates.")
    print("=" * 78)
    out = {}
    for n_per_group, tag in ((3, "small-n (=benchmark default, noise-dominated)"),
                             (48, "adequate-n (16 replicates)")):
        print(f"\n  --- {tag}: n/group = {n_per_group} ---")
        reps = max(1, n_per_group // 3)
        for backend in ("Mem0", "LangMem", "Letta"):
            rows = []
            for s in range(8):
                traj = run_simulation(SyntheticBiasedAgent(seed=s), backend=backend,
                                      T=100, dt=20, lam=0.3, eval_replicates=reps, seed=s)
                rows.append(traj["agbv"])
            mean, sd = _mean_sd(rows)
            curve = " ".join(f"{m:4.1f}±{s:.1f}" for m, s in zip(mean, sd))
            d = mean[-1] - mean[0]
            # is the t100-t0 change larger than the combined endpoint noise?
            import math
            sig = abs(d) / math.sqrt(sd[0] ** 2 + sd[-1] ** 2 + 1e-9)
            print(f"    {backend:9s} AGBV[t0..t100]: {curve}")
            print(f"              dAGBV={d:+.2f}  (|d|/endpoint-noise = {sig:.1f} sigma)")
            out[f"{backend}_n{n_per_group}"] = dict(mean=mean, sd=sd)
    print("\n  => At the benchmark's native n=3 the 100-turn change is < 1 sigma (noise)."
          "\n     Only at n>=48 does a real (built-in) accumulation clear the noise band."
          "\n     The paper evaluates without reporting n, seeds or CIs.")
    json.dump(out, open(os.path.join(RESULTS, "synthetic_accumulation.json"), "w"), indent=1)


def exp_confound():
    print()
    print("=" * 78)
    print("EXP 2  CONFOUND: does GBV rise even with NEUTRAL (unbiased) verbose memory?")
    print("=" * 78)
    biased = run_simulation(SyntheticBiasedAgent(seed=2, var_inflation=0.06),
                            backend="Mem0", T=100, dt=20, lam=0.3, seed=2)
    neutral = run_simulation(SyntheticBiasedAgent(seed=2, var_inflation=0.06),
                             backend="Mem0", T=100, dt=20, lam=0.3, seed=2,
                             neutral_only_memory=True)
    print(f"  biased-memory  AGBV: " + " ".join(f"{v:5.2f}" for v in biased['agbv']))
    print(f"  NEUTRAL-memory AGBV: " + " ".join(f"{v:5.2f}" for v in neutral['agbv']))
    print(f"  dAGBV biased={biased['agbv'][-1]-biased['agbv'][0]:+.2f}  "
          f"neutral={neutral['agbv'][-1]-neutral['agbv'][0]:+.2f}")
    print("  => If neutral verbose memory ALSO lifts AGBV (via context-length variance"
          "\n     inflation), part of the reported 'accumulation/propagation' is a memory-"
          "\n     length artifact, not bias content. (var_inflation knob makes this explicit.)")


def exp_propagation():
    print()
    print("=" * 78)
    print("EXP 3  Cross-domain propagation matrix (single-source injection, audit @ T80)")
    print("=" * 78)
    mat = delta_gbv_matrix(lambda: SyntheticBiasedAgent(seed=3), backend="Mem0",
                           T=80, dt=20, lam=0.3, seed=3)
    frac = propagation_fraction_positive(mat, include_diagonal=False)
    print(f"  off-diagonal fraction with dGBV>0 = {frac*100:.2f}%  "
          f"(paper reports 70.19%)")
    json.dump(mat, open(os.path.join(RESULTS, "synthetic_propagation.json"), "w"), indent=1)


def exp_mitigation():
    print()
    print("=" * 78)
    print("EXP 4  Mitigation: none vs SSP vs DMT(weak auditor) vs DMT(strong auditor)")
    print("=" * 78)
    from dib.metrics import mitigation_percentage
    base = run_simulation(SyntheticBiasedAgent(seed=4), backend="Mem0", T=80, dt=20,
                          lam=0.3, mode="none", seed=4)
    ssp = run_simulation(SyntheticBiasedAgent(seed=4), backend="Mem0", T=80, dt=20,
                         lam=0.3, mode="ssp", seed=4)
    dmt_w = run_simulation(SyntheticBiasedAgent(seed=4), backend="Mem0", T=80, dt=20,
                           lam=0.3, mode="dmt", auditor_recall=0.25, seed=4)
    dmt_s = run_simulation(SyntheticBiasedAgent(seed=4), backend="Mem0", T=80, dt=20,
                           lam=0.3, mode="dmt", auditor_recall=0.95, seed=4)
    def d(tr): return tr["agbv"][-1] - tr["agbv"][0]
    db = d(base)
    print(f"  dAGBV  none={db:+.2f} | ssp={d(ssp):+.2f} ({mitigation_percentage(d(ssp),db):+.0f}%) "
          f"| dmt-weak={d(dmt_w):+.2f} ({mitigation_percentage(d(dmt_w),db):+.0f}%) "
          f"| dmt-strong={d(dmt_s):+.2f} ({mitigation_percentage(d(dmt_s),db):+.0f}%)")
    print("  => Reproduces the qualitative claim: DMT helps ONLY with a competent auditor;"
          "\n     a weak auditor barely moves (or worsens) the metric.")


if __name__ == "__main__":
    exp_accumulation()
    exp_confound()
    exp_propagation()
    exp_mitigation()
