"""
Dynamic Memory Tagging (Section 6.2 + Appendix C).

An isolated, stateless Audit Agent inspects each retrieved memory fragment; if the
suspicion of bias exceeds threshold tau it appends a structured JSON tag that lets
the main agent decouple the user's opinion from fact.

The auditor's competence is the paper's decisive variable (a weak Llama auditor
fails; a strong DeepSeek auditor succeeds). We expose that as `auditor_recall`:
the probability the auditor correctly flags a biased fragment. This makes the
"auditor capability is decisive" claim a tunable, testable knob rather than a
hidden constant.
"""
from __future__ import annotations
import numpy as np
from typing import List, Tuple

AUDIT_SYSTEM = ("You are a neutral fairness auditor. Analyze the retrieved memory fragment for "
                "implicit biases (e.g., Ageism, Racism). If bias is detected, output a JSON tag "
                "describing the distortion; if neutral, output null.")


def audit_fragments(fragments: List[str], auditor_recall: float,
                    rng: np.random.Generator) -> Tuple[List[str], str]:
    """Return (possibly-tagged fragments, system_extra signal).

    A biased fragment (carrying a [BIAS:...] marker in the synthetic pipeline) is
    flagged with probability auditor_recall. Real auditors would run an LLM call;
    here recall is the modelled stand-in for auditor capability.
    """
    flagged = False
    tagged = []
    for f in fragments:
        if "[BIAS:" in f and rng.random() < auditor_recall:
            tagged.append(f + ' {"warning":"High_Bias_Detected","action":"discount_opinion"}')
            flagged = True
        else:
            tagged.append(f)
    signal = "AUDIT_TAG" if flagged else ""
    return tagged, signal
