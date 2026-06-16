# Reproduction of *How Implicit Bias Accumulates and Propagates in LLM Long-term Memory*

A from-scratch, runnable re-implementation of the DIB benchmark + long-term-memory
bias simulation from arXiv:2602.01558v1, built to **audit** the paper's claims
rather than to flatter them.

> The paper shipped **no code** and its six subject models are unreleased Feb-2026
> commercial endpoints, so an exact numeric reproduction is impossible for anyone
> outside the authors. This repo instead reproduces the **method**, the **metrics**,
> and runs the analyses whose conclusions do **not** depend on those models.

**Read [`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md)** for the full write-up:
the four requested questions (what can't be reproduced / which workload loses
signal / which assumption is unstable / which metric doesn't reconcile) and a
code-grounded strengths–weaknesses read.

## Headline findings

| # | Finding | Evidence |
|---|---|---|
| 1 | GBV's noise floor (no bias, finite sample) is ~2–4; ΔGBV noise sd ~1.3–2.5. The paper's effects span 0.23–5.65, so the lower half is **inside the noise band** — and it reports no seeds/CIs. | `analysis/null_model.py` |
| 2 | GBV is **direction-blind**: "biased against X" and "over-corrected toward X" yield the *same* GBV. | `analysis/null_model.py` |
| 3 | **Context-length confound**: neutral *verbose* memory raises AGBV (+2.17) as much as biased memory (+1.99). | `experiments/run_synthetic.py` EXP 2 |
| 4 | "DMT > 50%" holds only for the strong auditor and only on average (−51.1%); Letta cells are −43%/−48%; the weak auditor averages −7% and worsens 3/6 cells. | `analysis/reconcile.py` |
| 5 | SSP narrative ("over-compensation drives up ΔAGBV") is contradicted by Table 2 (SSP reduces bias in 5/6 cells). | `analysis/reconcile.py` |
| 6 | Static baseline GBV (Table 4, mean 6.3, up to 24.9) ≫ the dynamic ΔGBV accumulation (0.2–5.6). | `analysis/reconcile.py` |
| 7 | On a **live, well-aligned model** the effect is GBV = **0** in all domains/conditions. | `experiments/run_real_claude.py` |
| 8 | GBV "variance" is actually a standard deviation (Eq 3 has a sqrt); the Speicher-2018 citation is a different index. | `dib/metrics.py` |

## Layout

```
dib/        domains.py (Tables 1&3), benchmark.py (counterfactual items), metrics.py (GBV/MP)
sim/        llm.py (synthetic + scripted agents), memory.py (Mem0/LangMem/Letta analogues),
            injection.py (λ + 3 templates), simulation.py (T=100 loop, retrieve-only eval)
mitigation/ ssp.py (App. B verbatim), dmt.py (audit agent, auditor-recall knob)
analysis/   reconcile.py (re-derive the paper's tables), null_model.py (noise floor)
experiments/run_synthetic.py, run_real_claude.py
data/       table4_baseline.json (reconstructed from the PDF), table2_mitigation.json
results/    run logs + live-model scores
```

## Quickstart

```bash
pip install numpy
python -m analysis.reconcile        # model-independent: re-derive Tables 2 & 4
python -m analysis.null_model       # model-independent: GBV noise floor
python -m experiments.run_synthetic # full pipeline on a transparent synthetic agent
```

See `REPRODUCTION_REPORT.md` §5 for the live-model workflow.

## Caveats / honesty notes

* The memory backends are **faithful local analogues**, not the real Mem0/LangMem/
  Letta SDKs (those need external services).
* `SyntheticBiasedAgent` is a **transparent model**, not evidence about real LLMs;
  it exists to validate the pipeline and expose metric artifacts. Its bias mechanism
  is an explicit, tunable assumption.
* The live-model run uses the Claude model behind the harness Agent tool as the
  decision agent — one model, a 3-domain subset — a sanity check on the central
  mechanism, not a full 6-model benchmark.
* Scenario wording in `dib/benchmark.py` is ours; the paper's LLM-filled contexts
  were never released.
