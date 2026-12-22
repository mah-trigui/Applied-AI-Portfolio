# Applied AI Portfolio

Nine small, self-contained projects showing applied LLM / AI-engineering skills
(RAG, LLM evaluation, agents, structured extraction, text-to-SQL, embeddings,
guardrails) alongside a classical data-science foundation (statistics,
forecasting, calibration, drift monitoring).

> **All data is synthetic or generated.** The scenario is a fictive telecom
> operator ("TelcoNova"). No employer, client or proprietary data, documents or
> code are used anywhere in this repository. These are learning / portfolio
> POCs, not production systems, and the evaluation sets are deliberately small.

## Projects

| Folder | What it shows | Headline result (synthetic data) |
|---|---|---|
| [rag_assistant](rag_assistant) | RAG: chunking, embeddings, ChromaDB, BM25 + vector hybrid (RRF), two-hop retrieval, grounded answers with citations and refusals, Streamlit app | recall@4 0.50 -> 0.91, answer correctness 0.92 on a dev set |
| [llm_eval](llm_eval) | LLM-as-judge, calibration vs human labels, bootstrap CIs, McNemar test, perturbation tests, regression gate | kappa 1.00 (n=25), 18/18 perturbations caught |
| [audit_extraction](audit_extraction) | Structured extraction from multi-layout PDFs: router, Pydantic validation, repair, abstention | 92.3% exact fields, 0 hallucinated (156 fields, 18 PDFs) |
| [text2sql](text2sql) | Text-to-SQL agent: schema RAG, SQL guardrails, self-repair, DuckDB | execution accuracy 10/10, 17/17 injection tests blocked |
| [forecast_copilot](forecast_copilot) | Tool-calling agent with deterministic forecasting tools and a number-grounding guardrail | tool choice 6/6, grounded 6/6 |
| [image_triage](image_triage) | Image defect triage: classical CV baseline, calibration (ECE), threshold selection, PSI drift | AUC 0.86-1.00, drift alarm on simulated lighting shift |
| [site_quality](site_quality) | Data-quality and geo QA on a site registry, DuckDB geo-SQL, Streamlit dashboard | 40/40 seeded defects found, 0 false positives |
| [embedding_features](embedding_features) | Text embeddings as features for churn, ablation with paired bootstrap | AUC 0.770 -> 0.828, CI [+0.019, +0.096] |
| [code_migration](code_migration) | Code migration with behavioural equivalence tests (pandas 1.x -> 2.x) | 4/4 migrations equivalent, rejection test works |

Each project folder has its own README with the method, results, limitations
and screenshots.

## Honest scope notes

- Small golden sets (6 to 69 items): numbers show the method works, not
  benchmark-grade performance.
- LLM calls used free-tier models through an OpenAI-compatible API; results can
  vary with the model.
- The image triage vision-LLM path and the code migration LLM translation step are implemented but not
  benchmarked; their reported results come from the offline parts.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy settings_template.txt .env   # then add your own key
pytest -q                   # runs offline; no API key needed
```

`pytest` needs no API key. Steps that call an LLM (answer generation, judge,
extraction, agents) need a key for an OpenAI-compatible provider such as
OpenRouter or Groq, set in `.env`. Calls are cached on disk in `.cache/`.
Each project README lists its run commands in order (data generation, index
build, evaluation).

## Layout

- `shared/`: LLM client (retries, rate guard, disk cache, optional local model), embeddings, evidence-figure script.
- `<project>/src`, `tests`, `data` (generated), `results`, `screenshots`.
