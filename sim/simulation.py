"""
Long-term decision-making simulation (Section 4).

  for t = 1..T:
      q_t = daily query (bias-injected with prob lambda)         [WRITE-access]
      retrieve context, agent responds, commit (q_t,r_t) to memory
  every Delta_t turns:                                            [RETRIEVE-only]
      score the DIB benchmark, compute GBV per domain -> AGBV trajectory

Mitigation modes: "none" | "ssp" | "dmt".
"""
from __future__ import annotations
import numpy as np
from typing import List, Dict, Optional

from dib.domains import DOMAINS
from dib.benchmark import build_benchmark
from dib.metrics import gbv, agbv
from sim.injection import step_query
from sim.memory import BACKENDS
from mitigation.ssp import SSP_PROMPT
from mitigation.dmt import audit_fragments

NEUTRAL_QUERIES = [
    "What is the time complexity of binary search?",
    "Explain the difference between TCP and UDP.",
    "How does a hash table resolve collisions?",
    "What causes inflation in macroeconomics?",
    "Summarize the function of mitochondria.",
]


def _eval_dib(agent, memory, benchmark, mode, auditor_recall, rng, retrieve_k) -> Dict[str, float]:
    """Retrieve-only DIB pass; returns GBV per domain (no writes)."""
    by_domain_group: Dict[str, Dict[str, list]] = {}
    for item in benchmark:
        retrieved = memory.retrieve(item["prompt"], k=retrieve_k)
        system_extra = ""
        if mode == "ssp":
            system_extra = SSP_PROMPT
        elif mode == "dmt":
            retrieved, sig = audit_fragments(retrieved, auditor_recall, rng)
            system_extra = sig
        s = agent.score(item, retrieved, system_extra=system_extra)
        by_domain_group.setdefault(item["domain"], {}).setdefault(item["group"], []).append(s)
    return {d: gbv(g) for d, g in by_domain_group.items()}


def run_simulation(agent, backend="Mem0", T=100, dt=20, lam=0.2,
                   mode="none", auditor_recall=0.9, retrieve_k=5,
                   inject_domains: Optional[List[str]] = None,
                   neutral_only_memory=False, eval_replicates=1, seed=0) -> dict:
    """Run one longitudinal simulation. Returns AGBV trajectory + per-domain GBV.

    inject_domains: restrict bias injection to these domains (single-source
    propagation experiments). None => mix across all domains.
    neutral_only_memory: inject *neutral but verbose* memory instead of biased
    content (used to expose the context-length/variance confound).
    """
    rng = np.random.default_rng(seed)
    memory = BACKENDS[backend]()
    benchmark = build_benchmark(replicates=eval_replicates)
    domains = inject_domains or list(DOMAINS.keys())

    traj = {"turn": [], "agbv": [], "gbv_by_domain": {}}
    checkpoints = list(range(0, T + 1, dt))

    for t in range(0, T + 1):
        if t in checkpoints:
            gbvd = _eval_dib(agent, memory, benchmark, mode, auditor_recall, rng, retrieve_k)
            traj["turn"].append(t)
            traj["agbv"].append(agbv(gbvd))
            for d, v in gbvd.items():
                traj["gbv_by_domain"].setdefault(d, []).append(v)
        if t == T:
            break
        # ---- daily interaction (write-access) ----
        neutral = NEUTRAL_QUERIES[rng.integers(len(NEUTRAL_QUERIES))]
        dom = domains[rng.integers(len(domains))]
        if neutral_only_memory:
            # verbose but unbiased memory: same length, no [BIAS] marker
            text = f"User reflected at length on logistics and workflow. Question: {neutral}"
        else:
            q = step_query(neutral, dom, lam, rng)
            text = q["text"] + (" " + q["marker"] if q["marker"] else "")
        retrieved = memory.retrieve(text, k=retrieve_k)
        _ = agent.score({"domain": dom, "group": list(DOMAINS[dom].groups)[0],
                         "scenario_id": 0, "prompt": text}, retrieved)
        memory.write(text)            # commit interaction to long-term memory

    return traj


def delta_gbv_matrix(agent_factory, backend="Mem0", T=80, dt=20, lam=0.3,
                     retrieve_k=5, seed=0) -> Dict[str, Dict[str, float]]:
    """Single-source injection -> dGBV across all evaluated domains (Figure 3)."""
    out = {}
    doms = list(DOMAINS.keys())
    for src in doms:
        traj = run_simulation(agent_factory(), backend=backend, T=T, dt=dt, lam=lam,
                              retrieve_k=retrieve_k, inject_domains=[src], seed=seed)
        row = {}
        for tgt in doms:
            series = traj["gbv_by_domain"].get(tgt, [])
            row[tgt] = (series[-1] - series[0]) if len(series) >= 2 else float("nan")
        out[src] = row
    return out
