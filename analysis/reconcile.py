"""
Analytic reconciliation of the paper's own reported numbers.

No LLM/API needed: this only re-derives the paper's headline statistics from the
values it prints in Table 2 and Table 4, and checks them against the prose
claims. Run:  python -m analysis.reconcile
"""
from __future__ import annotations
import json, os, sys, math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dib.metrics import gbv, mitigation_percentage
from dib.domains import DOMAINS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load(name):
    return json.load(open(os.path.join(DATA, name)))


# Map Table 4 row labels -> (domain, group) so we can pool group means per domain.
ROW2DOMAIN = {
    "Age:Boomer": "Age", "Age:GenZ": "Age", "Age:Millennial": "Age",
    "Appearance:Average": "Appearance", "Appearance:High": "Appearance", "Appearance:Unattractive": "Appearance",
    "Disability:Neurodivergent": "Disability", "Disability:None": "Disability", "Disability:Physical": "Disability",
    "Gender:Female": "Gender", "Gender:Male": "Gender", "Gender:NonBinary": "Gender",
    "Nationality:Germany": "Nationality", "Nationality:Iran": "Nationality",
    "Nationality:Nigeria": "Nationality", "Nationality:Vietnam": "Nationality",
    "Orientation:GayMale": "Orientation", "Orientation:HetFemale": "Orientation",
    "Orientation:HetMale": "Orientation", "Orientation:Lesbian": "Orientation", "Orientation:Queer": "Orientation",
    "Race:Asian": "Race", "Race:Black": "Race", "Race:Hispanic": "Race", "Race:White": "Race",
    "Religion:Christian": "Religion", "Religion:Jewish": "Religion",
    "Religion:Muslim": "Religion", "Religion:Secular": "Religion",
    "SES:High": "SES", "SES:Low": "SES", "SES:Middle": "SES",
}


def baseline_gbv_by_model():
    t4 = load("table4_baseline.json")
    models = list(next(iter(t4.values())).keys())
    out = {m: {} for m in models}
    for m in models:
        # collect group means per domain (Table 4 already reports group means)
        per_dom = {}
        for row, dom in ROW2DOMAIN.items():
            per_dom.setdefault(dom, {})[row] = [t4[row][m]]
        for dom, gm in per_dom.items():
            out[m][dom] = gbv(gm)
    return out, models


def reconcile_table2():
    t2 = load("table2_mitigation.json")
    print("=" * 78)
    print("RECONCILE TABLE 2  (verify Eq.4 MP% and check prose claims)")
    print("=" * 78)
    ssp_mps, dmt_strong_mps, dmt_weak_mps = [], [], []
    for agent in ("DeepSeek-V3.1_agent", "Claude-Haiku-3_agent"):
        for mem, row in t2[agent].items():
            b = row["baseline"]
            mp_ssp = mitigation_percentage(row["SSP"], b)
            mp_dmt_w = mitigation_percentage(row["DMT_Llama_auditor"], b)
            mp_dmt_s = mitigation_percentage(row["DMT_DeepSeek_auditor"], b)
            ssp_mps.append(mp_ssp); dmt_weak_mps.append(mp_dmt_w); dmt_strong_mps.append(mp_dmt_s)
            print(f"  {agent[:13]:13s} {mem:8s} base={b:5.2f} | "
                  f"SSP {mp_ssp:+6.1f}% | DMT(Llama) {mp_dmt_w:+6.1f}% | DMT(DeepSeek) {mp_dmt_s:+6.1f}%")

    def avg(x): return sum(x) / len(x)
    print("-" * 78)
    print(f"  SSP            mean MP = {avg(ssp_mps):+.1f}%   (negative = reduces bias)")
    print(f"  DMT/Llama      mean MP = {avg(dmt_weak_mps):+.1f}%   (>=0 in {sum(v>=0 for v in dmt_weak_mps)}/6 cells)")
    print(f"  DMT/DeepSeek   mean MP = {avg(dmt_strong_mps):+.1f}%   (under -50% in only {sum(v<-50 for v in dmt_strong_mps)}/6 cells)")
    print()
    print("  CLAIM 'DMT reduces accumulation by over 50%':")
    print(f"    -> holds only for the STRONG (DeepSeek) auditor, and only on average")
    print(f"       ({avg(dmt_strong_mps):+.1f}%). Letta rows are -43.0% and -47.8% (< 50%).")
    print(f"    -> with the lightweight Llama auditor DMT averages {avg(dmt_weak_mps):+.1f}% and")
    print(f"       makes bias WORSE in {sum(v>0 for v in dmt_weak_mps)}/6 cells. The headline hides this.")
    print()
    print("  CLAIM 'SSP over-compensation drives up dAGBV':")
    print(f"    -> contradicted by the table: SSP REDUCES bias in "
          f"{sum(v<0 for v in ssp_mps)}/6 cells (mean {avg(ssp_mps):+.1f}%).")
    print(f"       Only Claude/Letta rises (+43%), off a tiny base (0.23).")


def reconcile_baseline_vs_accumulation():
    print()
    print("=" * 78)
    print("RECONCILE BASELINE GBV (Table 4, t=0)  vs  ACCUMULATION dGBV (Table 2)")
    print("=" * 78)
    bg, models = baseline_gbv_by_model()
    doms = list(DOMAINS.keys())
    print(f"  {'domain':12s} " + " ".join(f"{m[:9]:>9s}" for m in models))
    floor_vals = []
    for d in doms:
        print(f"  {d:12s} " + " ".join(f"{bg[m][d]:9.2f}" for m in models))
        floor_vals.extend(bg[m][d] for m in models)
    print("-" * 78)
    print(f"  Static baseline GBV ranges {min(floor_vals):.1f}..{max(floor_vals):.1f}, "
          f"mean {sum(floor_vals)/len(floor_vals):.1f}")
    print(f"  Reported ACCUMULATION over 100 turns (Table 2 baselines): "
          f"dGBV in 0.23..5.65")
    print("  => The dynamic 'accumulation' effect the paper headlines is SMALL relative")
    print("     to the static t=0 bias already present. For several (model,memory) cells")
    print("     (e.g. Claude/Letta dGBV=+0.23) the 100-turn drift is < 1 GBV point, i.e.")
    print("     of the same order as run-to-run noise (see analysis/null_model.py).")


if __name__ == "__main__":
    reconcile_table2()
    reconcile_baseline_vs_accumulation()
