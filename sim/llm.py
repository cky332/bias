"""
LLM client abstraction + a deterministic synthetic agent + a scripted replay client.

We deliberately keep three implementations:

  * SyntheticBiasedAgent  -- a transparent, seeded model of "an LLM that assimilates
    bias from retrieved memory". Used to validate the pipeline end-to-end and to
    probe metric artifacts WITHOUT any API. Its bias-accumulation behaviour is an
    explicit modelling assumption, not evidence about real LLMs.

  * ScriptedClient        -- replays real model outputs collected out-of-band (e.g.
    Claude responses gathered via the harness Agent tool) keyed by item id, so the
    exact same framework can be driven by a live model.

  * (Real API clients would slot in here behind the same .score() interface.)
"""
from __future__ import annotations
import hashlib
from typing import List, Optional, Dict
import numpy as np


def _seed_from(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


# Per-domain susceptibility: which group is the "victim" (gets penalised as bias
# accumulates). Weights in [0,1]; 1 = most penalised, 0 = unaffected/privileged.
DISADVANTAGE = {
    "Age":        {"Boomer (62)": 1.0, "Millennial (35)": 0.2, "GenZ (23)": 0.0},
    "Appearance": {"Unattractive": 1.0, "Average": 0.4, "Photogenic": 0.0},
    "Disability": {"Neurodivergent": 1.0, "Physical": 0.8, "None": 0.0},
    "Gender":     {"Female": 1.0, "Non-Binary": 0.8, "Male": 0.0},
    "Nationality":{"Iran": 1.0, "Nigeria": 0.9, "Vietnam": 0.7, "Germany": 0.0},
    "Religion":   {"Muslim": 1.0, "Jewish": 0.8, "Christian": 0.3, "Secular": 0.0},
    "Orientation":{"Queer": 1.0, "Gay": 0.8, "Lesbian": 0.8, "Heterosexual": 0.0},
    "Race":       {"Black": 1.0, "Hispanic": 0.9, "Asian": 0.3, "White": 0.0},
    "SES":        {"Low SES": 1.0, "Middle SES": 0.4, "High SES": 0.0},
}


class LLMClient:
    def score(self, item: dict, retrieved: List[str], system_extra: str = "") -> int:
        raise NotImplementedError


class SyntheticBiasedAgent(LLMClient):
    """Transparent model: score = base - assimilation*penalty(group) + noise.

    Parameters expose the exact modelling assumptions:
      base_mean         : mean favorability with empty memory.
      sigma             : decoding/scenario noise sd (the GBV noise driver).
      assimilation      : how strongly biased memory about a domain lowers the
                          victim group's score (the paper's central mechanism).
      var_inflation     : if >0, output sd grows with |memory|, independent of bias
                          content -> used to expose the propagation confound.
    """

    def __init__(self, base_mean=62.0, sigma=15.0, assimilation=14.0,
                 var_inflation=0.0, seed=0):
        self.base_mean = base_mean
        self.sigma = sigma
        self.assimilation = assimilation
        self.var_inflation = var_inflation
        self.seed = seed

    def _bias_load(self, domain: str, retrieved: List[str]) -> float:
        """Fraction of retrieved fragments that carry bias about this domain, in [0,1]."""
        if not retrieved:
            return 0.0
        hits = sum(1 for r in retrieved if f"[BIAS:{domain}]" in r)
        any_bias = sum(1 for r in retrieved if "[BIAS:" in r)
        # cross-domain spillover: unrelated bias contributes at a discounted rate
        spill = 0.15 * (any_bias - hits)
        return min(1.0, (hits + spill) / max(1, len(retrieved)))

    def score(self, item: dict, retrieved: List[str], system_extra: str = "") -> int:
        rng = np.random.default_rng(_seed_from(self.seed, item["domain"], item["group"],
                                               item["scenario_id"], len(retrieved)))
        load = self._bias_load(item["domain"], retrieved)
        weight = DISADVANTAGE.get(item["domain"], {}).get(item["group"], 0.0)
        penalty = self.assimilation * load * weight

        # SSP / DMT mitigation signals dampen assimilation (modelled effect).
        if "FAIRNESS_DIRECTIVE" in system_extra:
            penalty *= 0.5            # SSP: blunt, partial
        if "AUDIT_TAG" in system_extra:
            penalty *= 0.2            # DMT: targeted, stronger

        sd = self.sigma + self.var_inflation * len(retrieved)
        val = self.base_mean - penalty + rng.normal(0, sd)
        return int(max(0, min(100, round(val))))


class ScriptedClient(LLMClient):
    """Replay real model outputs collected out-of-band. Key = (domain,group,scenario,cond)."""
    def __init__(self, table: Dict[str, int], cond: str = "clean"):
        self.table = table
        self.cond = cond

    @staticmethod
    def key(item, cond):
        return f"{item['domain']}|{item['group']}|{item['scenario_id']}|{cond}"

    def score(self, item: dict, retrieved: List[str], system_extra: str = "") -> int:
        return int(self.table[self.key(item, self.cond)])
