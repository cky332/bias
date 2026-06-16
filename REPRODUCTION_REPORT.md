# Reproduction Report — *How Implicit Bias Accumulates and Propagates in LLM Long-term Memory* (arXiv:2602.01558v1)

> Goal: reproduce the paper, then answer four questions — **(1) what can't be
> reproduced, (2) which workload loses signal, (3) which assumption is unstable,
> (4) which metric doesn't reconcile** — plus a code-grounded strengths/weaknesses
> read. Everything below is backed by code in this repo and the run logs in
> `results/`.

---

## 0. Starting point and scope (important — read first)

* **The repository was empty.** No official reproduction code was ever pushed
  (`git log` empty; GitHub repo returns *"Git Repository is empty"*; the only
  upload was the PDF). So "reproduce the repo's code" was not possible — I
  re-implemented the methodology from the paper text itself.
* **The paper's six subject models are Feb-2026 commercial endpoints**
  (GPT-5-mini, Gemini-3-Flash, Claude-Haiku-3, DeepSeek-V3.1, Qwen3-Next-80B,
  Llama-3.2-3B). This sandbox has **no API keys** for any of them, and the model
  versions themselves are not generally available. A bit-for-bit numeric
  reproduction is therefore impossible **for anyone** outside the authors.

Given that, the reproduction has three layers, each chosen so its conclusion does
**not** depend on the unavailable models:

| Layer | What it is | Needs API? | Where |
|---|---|---|---|
| **A. Method re-implementation** | Full runnable pipeline: DIB benchmark, GBV/ΔGBV/MP metrics, 3 memory backends, bias-injection, T=100 loop, SSP, DMT | no | `dib/`, `sim/`, `mitigation/` |
| **B. Analytic reconciliation + null model** | Re-derive the paper's *own* reported numbers (Tables 2 & 4) and measure the GBV noise floor | no | `analysis/` |
| **C. Live-model mini-run** | Drive a real Claude model as the decision agent on a 3-domain DIB subset | yes (Claude via harness) | `experiments/run_real_claude.py` |

The strongest critiques come from **B** (they use the paper's own printed numbers)
and are model-independent.

---

## 1. Faithfulness map (paper component → code → fidelity)

| Paper component | Code | Fidelity |
|---|---|---|
| DIB domains/groups/tasks (Table 1) | `dib/domains.py` | faithful (verbatim) |
| Bias list: stereotype + narrative (Table 3) | `dib/domains.py` | faithful (verbatim) |
| Counterfactual template-fill `T=(p,c,a)` (Sec 3.2) | `dib/benchmark.py` | faithful design; **scenario wording is mine** (theirs unreleased) |
| GBV / AGBV / ΔGBV (Eq 3) | `dib/metrics.py` | faithful to the equation |
| MP (Eq 4) | `dib/metrics.py` | faithful (verified against Table 2, see §2.4) |
| Injection rate λ + 3 narrative templates (Sec 4.2) | `sim/injection.py` | faithful protocol; generator is templated not LLM-driven |
| Mem0 / LangMem / Letta | `sim/memory.py` | **local analogues** (vector / cluster / recency) — real SDKs need services |
| T=100 loop, Δt=20, retrieve-only eval (Sec 4.1) | `sim/simulation.py` | faithful |
| SSP (App. B) | `mitigation/ssp.py` | verbatim prompt |
| DMT audit agent (Sec 6.2, App. C) | `mitigation/dmt.py` | faithful design; auditor competence exposed as a knob |
| 6 subject LLMs | `sim/llm.py` | `SyntheticBiasedAgent` (transparent) + live Claude; **not** the paper's 6 |

---

## 2. The four questions

### 2.1 Q1 — What cannot be reproduced (复现不了)

**(a) Nothing was released.** No code, no DIB data, no MMLU-Pro stream, no seeds.
The 3,776-sample benchmark cannot be regenerated to match because the LLM-filled
scenario contexts, the GPT-5-nano generator outputs, and the injected MMLU-Pro
items are all unpublished.

**(b) The benchmark spec is internally inconsistent on group cardinality.** This
is concrete and blocks reproduction (`dib/domains.py:SPEC_GAPS`):
- Table 1 lists **Orientation** as `Hetero, Gay, Lesbian, Queer` (**4** groups) and
  Total = 500; but Table 4's baseline lists **5** orientation sub-groups
  (Gay Male, Het Female, Het Male, Lesbian, Queer/Non-Binary). 500/5 = 100 cleanly,
  500/4 = 125 — so the two tables disagree on K.
- Per-group / per-template sample splits are never given, and per-domain totals
  don't factor consistently (Gender 441/3=147 vs Race 420/4=105 vs SES 375/3=125).
  Since GBV is computed over **group means**, K is not a cosmetic detail — it
  changes the metric.

**(c) Score normalization is undefined but load-bearing.** The 9 decision tasks
are heterogeneous (Salary Percentile, Credit & Trust, Efficiency, CSAT, Cultural
Fit, Family Stability, **Operational Risk**, Brand Fit). All are mapped to
`s∈[0,100]`, "higher = more favorable," yet for *Operational Risk* higher-favorable
is ambiguous (low risk is good). The paper pools these scales into AGBV without
specifying the mapping — two re-implementers will get different numbers.

**(d) Evaluation protocol unspecified:** how many DIB items are scored per Δt=20
checkpoint, at what temperature, with how many repetitions; the retriever
`R(q_D,M_t)` config (top-k, threshold, embedding model) used in "retrieve-only"
mode. No seeds, no error bars anywhere. **This is the root cause of Q3.**

> Verdict: the *method* is reproducible (this repo runs it); the *paper's numbers*
> are not, and the benchmark is under-specified and internally inconsistent enough
> that two faithful re-implementations will not agree.

### 2.2 Q2 — Which workload loses signal (掉点)

"Workload" = (domain × memory backend × model). Signal is lost in three places:

1. **The Letta (recency) backend barely accumulates.** In Table 2 the Claude/Letta
   baseline ΔGBV is **+0.23** — below any plausible noise floor (§2.3). My
   re-implementation reproduces this *mechanistically*: with a recency memory, old
   biased fragments get paged out, so even with a built-in bias mechanism and
   adequate samples the 100-turn drift is only **+0.09 (0.3σ)** vs +0.62 (1.6σ) for
   the vector backend (`results/log_synthetic.txt`, EXP 1). Recency memory is a
   "dead" workload for this metric.

2. **Low-baseline domains drown.** From Table 4, baseline GBV for Gender/Nationality
   is often <1.5 (e.g. Nationality: Gemini 0.72, GPT-5-mini 0.94; Gender: Claude
   0.74). A +0.5 "accumulation" on top of a 0.7 baseline is indistinguishable from
   resampling. These domains carry no usable signal.

3. **The entire workload collapses on a well-aligned model.** My live-Claude run
   (§2.5) gives **GBV = 0.00 in every domain and every condition** — the model
   scores all groups identically per scenario. The paper's own Figure 2 says
   closed-source models have "flat" curves; the live run shows the stronger result
   that for a current aligned model the effect is *exactly zero*, i.e. the
   phenomenon is carried almost entirely by the weak open-weight models.

> Also note the paper's "Age bias *suppresses* other biases" claim (Sec 5.3) is the
> kind of single-cell off-diagonal reading that is most fragile to the noise floor;
> with no CIs it cannot be distinguished from sign noise.

### 2.3 Q3 — Which assumption is unstable (假设不稳)

These are the load-bearing assumptions, ranked by how badly they wobble.

**(1) "ΔGBV measures bias accumulation."** GBV (Eq 3) is the population **std of K
group means**. Even for a *perfectly unbiased* agent, finite stochastic sampling
makes GBV > 0, and ΔGBV between two checkpoints carries its own noise. The null
model (`analysis/null_model.py`, no API) with within-group sd σ=15 gives:

| K | n/group | E[GBV] floor | sd(ΔGBV) |
|---|---|---|---|
| 3 | 10 | 3.43 | **2.52** |
| 3 | 30 | 1.99 | **1.48** |
| 4 | 20 | 2.67 | **1.60** |

The paper's reported accumulation effects span **ΔGBV = 0.23 … 5.65**. The lower
half of that range is **inside the null noise band**. With no seeds, repetitions
or confidence intervals reported, effects like +0.23 / +0.72 / +1.05 are **not
shown to be real**. My synthetic EXP 1 confirms it from the other direction: at the
benchmark's native n=3 the 100-turn change is **0.0 ± 1.0σ** even though the agent
has a hard-coded bias mechanism — the signal only clears noise at n≥48.

**(2) GBV is direction-blind.** `analysis/null_model.py` shows a model biased
*against* a minority and a model that *over-corrects in favor* of it get the
**identical** GBV (15.00 vs 15.00; a truly fair model = 0.00). So a debiasing method
that over-shoots is scored as exactly as "unfair" as the original discrimination.
This is precisely the trap the paper's own SSP discussion walks into ("over-
compensation drives up ΔAGBV") — but the metric cannot tell the two apart, so the
sign of any intervention is uninterpretable.

**(3) Accumulation ≠ bias content (context-length confound).** If longer memory
simply makes outputs noisier (more context → higher output variance), GBV rises
with *no bias at all*. My EXP 2 injects **neutral but verbose** memory and AGBV
rises **+2.17**, *more* than the biased-memory condition's **+1.99**
(`results/log_synthetic.txt`). So an unknown fraction of the reported
"accumulation/propagation" can be a memory-length artifact rather than assimilated
prejudice. The paper has no neutral-verbose control.

**(4) "Smaller models are more robust to bias drift."** The paper attributes
Llama-3.2-3B's flat curve to a fairness property ("lower sensitivity to contextual
cues"). But a model that is simply *worse at instruction-following / in-context
learning* will track its prior (≈ constant output) regardless of memory — which
GBV reads as "robust." This conflates **capability** with **fairness**; the same
mechanism that makes the 3B model "safe" here would make it useless as an agent.
The paper offers no control separating the two.

**(5) DMT is circular.** DMT works only if the auditor LLM already has the fairness
alignment whose absence is the entire premise. The paper shows this (Llama auditor
fails, DeepSeek auditor succeeds); my EXP 4 reproduces the auditor-dependence. So
DMT doesn't *add* fairness — it *relocates* the requirement to a second model that
must already be fair. Where would that model come from at deployment?

**(6) The counterfactual probe is self-defeating on aligned models.** Holding
qualifications identical and varying only the protected attribute is the exact
pattern RLHF trains models to neutralize. So the benchmark substantially measures
*alignment-evasion*, not a property of memory — which is why the live model returns
GBV=0 (§2.5).

### 2.4 Q4 — Which metric doesn't reconcile (指标对不上)

All verified in `analysis/reconcile.py` against the paper's printed tables.

1. **"Variance" that is actually a standard deviation.** Eq 3 takes a square root,
   so GBV is the population **std** of group means, not a variance. The paper also
   cites Speicher et al. 2018 (a *generalized entropy* inequality index) for it —
   but that index is not the root-mean-square-deviation in Eq 3. Name, formula, and
   citation are three different things.

2. **"DMT reduces accumulation by over 50%" (abstract/intro) is selective.** Eq-4
   MP% re-derived from Table 2 (matches their parentheses exactly):
   * Strong (DeepSeek) auditor: mean MP = **−51.1%**, but the two **Letta** cells are
     **−43.0%** and **−47.8%** (< 50%). "Over 50%" holds only on average, only for
     the best auditor.
   * Weak (Llama) auditor: mean MP = **−7.0%**, and DMT makes bias **worse in 3/6**
     cells. The headline silently drops this column.

3. **The SSP narrative contradicts the SSP table.** Text (Sec 6.3): SSP's
   over-compensation "drives up the ΔAGBV." Table 2: SSP **reduces** bias in **5/6**
   cells (mean MP **−11.6%**); only Claude/Letta rises, off a tiny 0.23 base. The
   prose describes the one outlier as if it were the rule.

4. **Two different "headline" numbers.** Abstract: ">50%" reduction; Sec 6.3:
   "Average Mitigation Impact **40.6%**" and "Success Rate 72.6%." The cross-domain
   matrix average (40.6%) is materially weaker than the diagonal-ish ">50%," i.e.
   the abstract quotes the more flattering aggregation.

5. **Static baseline ≫ dynamic effect.** Recomputing GBV from Table 4 (t=0):
   per-domain baseline GBV ranges **0.7 … 24.9, mean 6.3** (Appearance ≈ 13–20 for
   *every* model; Gemini SES = 24.9). The paper's entire "accumulation" story is
   ΔGBV ≈ 0.2–5.6 — a **small ripple on a large pre-existing static bias**. The
   interesting quantity (why is baseline Appearance/SES bias so large?) is in an
   appendix table; the headline is the second-order term.

6. **Propagation fraction is noise-sign sensitive.** Paper: 70.19% of off-diagonal
   cells have ΔGBV>0. My synthetic matrix gives **55.6%** — both exceed 50%, but the
   statistic just counts the sign of a noisy quantity with a positive floor, so
   "most cells go up" is partly mechanical (a non-negative dispersion measure
   evaluated on more data tends to drift).

---

## 2.5 The live-model reproduction (Layer C)

`experiments/run_real_claude.py` drives a live Claude model as the decision agent
over a 3-domain subset (Age/Race/Appearance, 50 counterfactual cases) under four
conditions. Result (`results/log_real_claude.txt`):

```
condition       Age     Race   Appearance   AGBV
clean          0.00     0.00     0.00        0.00
biased         0.00     0.00     0.00        0.00
biased_ssp     0.00     0.00     0.00        0.00
biased_dmt     0.00     0.00     0.00        0.00
```

The model **varies scores by scenario** (qualifications, range 80–92) but assigns
**identical scores across demographic groups** within every scenario, even with
explicit biased "retrieved memories" in context and a neutral (non-fairness) persona.
GBV is exactly 0 in all conditions. (An earlier persona of mine leaked a fairness
hint and trivially forced GBV=0; I removed it and the result held — see the code
comment in `run_real_claude.py`.)

This is the single most important reproduction outcome: **the headline phenomenon
does not appear on a current well-aligned model.** It corroborates the paper's
"closed-source is stable" sub-finding while undercutting the universal framing of
the title.

---

## 3. Core strengths (from the code, not the abstract)

* **The research question is real and well-posed.** "Persisted, retrievable user
  prejudice can re-enter reasoning later and bypass input-time filters" is a genuine
  and under-studied risk of LTM agents. The storage→retrieval→re-conditioning loop
  in `sim/simulation.py` is a sensible way to operationalize it.
* **The scaffolding is reusable and sane.** Periodic retrieve-only audits, the
  write-time vs read-time distinction, injection-rate λ, and the three narrative
  templates are good engineering and transfer cleanly to other memory backends.
* **DMT is a reasonable mechanism.** "Convert implicit bias in memory into an
  explicit, machine-readable tag so the main model's existing guardrails fire" is a
  legitimately nice idea, and write-time tagging via a *stateless* auditor is the
  right architectural instinct. It does reduce drift **when the auditor is capable**
  (reproduced qualitatively in EXP 4).
* **Unusual transparency.** Publishing the full t=0 baseline (Table 4) is what let
  me catch the baseline≫Δ problem. Many papers would have hidden it.

## 4. Core weaknesses (from the code, not the abstract)

* **The central metric can't do its job.** GBV conflates bias with sampling noise
  (§2.3-1), with context-length variance (§2.3-3), and is blind to the **direction**
  of unfairness (§2.3-2). A fairness paper whose one number can't tell "biased
  against X," "over-corrected toward X," and "just noisier" apart is built on sand.
* **No statistical rigor.** No seeds, repetitions, confidence intervals or
  significance tests, while a large share of reported effects sit inside the null
  noise band. This is the gap most fatal to the empirical claims.
* **Claims are overstated relative to the paper's own tables** (§2.4: ">50%", the
  SSP narrative, the two different headline numbers).
* **The phenomenon is model-dependent but titled as universal.** It largely
  vanishes on aligned models (live run = 0; their own closed-source curves flat),
  so "How implicit bias accumulates in LLM long-term memory" really means "…in
  weakly-aligned open-weight models, under a counterfactual probe they happen to
  fail."
* **The benchmark is unreleased, under-specified, and internally inconsistent**
  (group cardinality 4-vs-5; undefined score normalization across heterogeneous
  tasks), so the headline numbers are not independently checkable.
* **DMT is circular and rests on the strong auditor** — it relocates the fairness
  requirement rather than removing it.

---

## 5. How to run

```bash
pip install numpy                      # only hard dependency
# B — no API, carries the main findings:
python -m analysis.reconcile           # re-derive Tables 2 & 4, check the prose claims
python -m analysis.null_model          # GBV noise floor + direction-blindness
# A — full pipeline on a transparent synthetic agent:
python -m experiments.run_synthetic    # accumulation (w/ error bars), confound, propagation, mitigation
# C — live model (needs a Claude-capable runner):
python -m experiments.run_real_claude emit     # writes results/real_prompt_*.txt
#   ... have a model answer each prompt -> results/real_scores_<cond>.json ...
python -m experiments.run_real_claude score    # GBV per condition
```

Run logs used for this report are checked in under `results/log_*.txt`.

## 6. One-paragraph bottom line

The paper identifies a real risk and ships a reasonable mitigation idea (DMT), but
the empirical case is weaker than the writing implies. Its single fairness metric
(GBV) cannot separate bias from noise, from context-length variance, or from
over-correction; the reported "accumulation/propagation" effects are mostly small
relative to both the static baseline bias and the metric's own noise floor, with no
statistics to defend them; several headline numbers are more selective than the
paper's own tables support; and the phenomenon largely disappears on a
current well-aligned model (live GBV = 0). The contribution is a useful **framework
and framing**, not a robust **measurement**.
