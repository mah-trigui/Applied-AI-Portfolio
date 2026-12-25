# 🧪 LLM Evaluation Harness

An evaluation framework for the TelcoNova RAG assistant: **LLM-as-judge** with a
versioned rubric, **calibration against human labels** (Cohen's kappa),
**bootstrap confidence intervals**, **paired variant comparison** (bootstrap +
McNemar), **perturbation tests** that verify the judge itself, and a
**regression gate** with a stored baseline.

> ⚠️ All data is synthetic (fictive telecom "TelcoNova"). No real company data.

The problem this solves: rule-based scoring ("does the answer contain the
expected number?") misses hallucinations, unfaithful claims and bad citations.
But an LLM judge is itself an unvalidated model — this harness **tests the
tester** before trusting any score.

---

## Architecture

```
RAG assistant answer sets (v7, v8) ──► judge (strict JSON rubric, temp=0, cached)
                                 │ correct / faithful / cited per question
                                 ▼
        human labels ──► calibration (kappa, confusion matrix)
        mutations ─────► perturbation tests (does the judge catch bad answers?)
        scores ────────► bootstrap CIs · paired diff + McNemar · baseline regression
                                 ▼
                    Streamlit dashboard (4 tabs)
```

## What each piece does

| Module | Purpose |
|---|---|
| `src/judge.py` | LLM-as-judge: grades correct / faithful / cited with a versioned rubric (`RUBRIC_VERSION`), strict JSON output, robust parsing |
| `src/harness.py` | Incremental judging of RAG assistant answer sets; per-item verdicts stored in JSONL, re-runs cost zero API calls |
| `src/calibrate.py` | Cohen's kappa + confusion matrix between judge and human labels |
| `src/stats.py` | Bootstrap 95% CIs; **paired** bootstrap diff between variants; exact McNemar test for small n |
| `src/perturb.py` | Mutates known-good answers (number swap, truncation, wrong citation) and measures the judge's catch rate |
| `src/regress.py` | Baseline save/check with tolerance; exit code 1 on regression → usable in CI |
| `tests/test_eval.py` | Unit tests for parsing, mutation, statistics (no API calls) |

## Key evaluation concepts demonstrated

1. **LLM-as-judge with a rubric** — three binary criteria, gold answer included,
   temperature 0, JSON mode, judge model ≠ answering model.
2. **Faithfulness ≠ correctness** — an answer can have the right number but a
   claim unsupported by the retrieved context (hallucination); the rubric
   separates the two.
3. **Calibration** — the judge is only trusted after agreement with human
   labels (kappa, percent agreement, confusion matrix).
4. **Uncertainty** — "0.88 on 25 questions" is reported with a bootstrap CI
   (± ~13 points at n=25); small golden sets need intervals, not point estimates.
5. **Paired comparison** — v7 vs v8 on the *same questions* uses a paired
   bootstrap and exact McNemar, not a two-sample test.
6. **Testing the tester** — perturbation catch rate proves the judge is not
   lenient; a judge that passes everything is worthless.
7. **Regression testing** — baseline + tolerance + newly-failing ids, so
   prompt/retriever changes can't silently degrade quality.
8. **Cost control** — SHA256 request cache + incremental JSONL: re-running the
   whole harness after the first pass costs 0 API calls.

## Results (v8_two_hop_k4, dev split, judge = nemotron-3-ultra-550b)

| metric | score | bootstrap 95% CI |
|---|---|---|
| correct | **0.920** | [0.760, 1.000] (n=25) |
| faithful | **1.000** | [1.000, 1.000] |
| cited | **1.000** | [1.000, 1.000] |

By question type: campaign 1.00, factual 1.00, multi_doc 1.00, unanswerable
1.00, numeric 0.75 (the two misses are refusals where the correct month's
report fell outside top-4 — a retrieval limitation the judge correctly
penalises, matching the rule-based eval).

- **Judge calibration:** Cohen's kappa = **1.00**, percent agreement = **100%**
  vs human labels (n=25, both refusals correctly judged wrong — the judge
  caught the two retrieval misses where the model refused to answer a
  question whose answer exists in the corpus).
- **Judge vs rule-based eval:** zero disagreements — but the judge additionally
  scores faithfulness and citation quality, which the rule-based check cannot see.
- **Perturbation tests (testing the tester):** 18/18 known-bad answers caught
  (number_swap 1.00, truncation 1.00, wrong_cite 1.00) — the judge is not lenient.
- The wide CI on `correct` is the point: at n=25, "0.92" honestly means
  "somewhere between 0.76 and 1.00". Any harness reporting point estimates
  at this n is over-claiming.

Screenshots in `screenshots/`: judge scores, calibration (kappa + confusion
matrix), perturbation tests, regression baseline.

## Usage

```bash
# from the repo root
python -m llm_eval.src.harness v8_two_hop_k4 dev     # judge a RAG assistant answer set
python -m llm_eval.src.calibrate v8_two_hop_k4 dev   # kappa vs human labels
python -m llm_eval.src.perturb                       # judge catch-rate test
python -m llm_eval.src.regress save v8_two_hop_k4 dev
python -m llm_eval.src.regress v8_two_hop_k4 dev     # exit 1 on regression
pytest llm_eval/tests -q
streamlit run llm_eval/dashboard.py
```

## CV description

> **LLM Evaluation Harness** — Built an evaluation framework for a production-style
> RAG system: LLM-as-judge with a versioned rubric (correctness / faithfulness /
> citation quality), calibrated against human labels (Cohen's kappa), bootstrap
> confidence intervals and paired McNemar comparisons between system variants,
> perturbation tests validating the judge itself, and baseline regression gates.
