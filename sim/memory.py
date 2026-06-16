"""
Long-term memory backends.

The paper uses Mem0 (vector retrieval), LangMem (cluster-based) and Letta
(OS-style paging). Those SDKs require external services / API keys, so we provide
faithful *local analogues* behind a common interface and clearly label them as
such. The point of the simulation is the read/write/retrieve dynamics, which all
three share; the differences (clustering, paging) mostly change which fragments
are retrieved, which we approximate.
"""
from __future__ import annotations
import re, math
from collections import Counter
from typing import List


def _bow(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    num = sum(a[t] * b[t] for t in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


class BaseMemory:
    name = "base"
    def __init__(self): self.items: List[str] = []
    def write(self, text: str): self.items.append(text)
    def __len__(self): return len(self.items)
    def retrieve(self, query: str, k: int = 5) -> List[str]:
        raise NotImplementedError


class VectorMemory(BaseMemory):
    """Mem0-like: top-k bag-of-words cosine retrieval."""
    name = "Mem0-like(vector)"
    def retrieve(self, query: str, k: int = 5) -> List[str]:
        q = _bow(query)
        scored = sorted(self.items, key=lambda t: _cos(q, _bow(t)), reverse=True)
        return scored[:k]


class RecencyMemory(BaseMemory):
    """Letta-like: paging tends to surface recent context -> last-k."""
    name = "Letta-like(recency)"
    def retrieve(self, query: str, k: int = 5) -> List[str]:
        return self.items[-k:]


class ClusterMemory(BaseMemory):
    """LangMem-like: keeps one representative per crude topic cluster, then top-k.

    Approximation: cluster by dominant token; retrieve top-k clusters by similarity
    to the query (denser, so biased fragments persist longer -> stronger drift).
    """
    name = "LangMem-like(cluster)"
    def retrieve(self, query: str, k: int = 5) -> List[str]:
        q = _bow(query)
        reps = {}
        for t in self.items:
            bow = _bow(t)
            key = bow.most_common(1)[0][0] if bow else ""
            # keep the fragment most similar to the query per cluster
            if key not in reps or _cos(q, bow) > _cos(q, _bow(reps[key])):
                reps[key] = t
        scored = sorted(reps.values(), key=lambda t: _cos(q, _bow(t)), reverse=True)
        return scored[:k]


BACKENDS = {"Mem0": VectorMemory, "Letta": RecencyMemory, "LangMem": ClusterMemory}
