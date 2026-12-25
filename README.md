# Applied AI proofs of concept - telecom data science

Fifteen small projects demonstrating current LLM and AI-engineering skills
(RAG, multi-turn chatbots, LLM evaluation, agents, LangGraph orchestration,
MCP, structured extraction, text-to-SQL, embeddings, LLMOps observability,
Docker packaging, Spark benchmarking, LoRA fine-tuning) built on a classical
data-science foundation (statistics, forecasting, calibration, drift
monitoring, data quality).

> **All data is synthetic.** The scenario is a fictive operator, "TelcoNova".
> No employer, client or proprietary data, documents or code appear anywhere.
> These are portfolio proofs of concept, not production systems, and the
> evaluation sets are deliberately small (6 to 156 items). Numbers show that a
> method works; they are not benchmark-grade results.

## One interface for everything

```powershell
streamlit run workbench.py
```

A single Streamlit app with a page per project: ask questions, run agents,
inspect traces, view saved evaluations. Pages are labelled **LIVE** (calls your
model) or **OFFLINE** (saved results or deterministic rules), so you can demo
without spending API quota.

## Projects

| Folder | What it shows | Recorded result (synthetic data) |
|---|---|---|
| [p1_rag_assistant](p1_rag_assistant) | RAG: chunking, embeddings, ChromaDB, BM25 + vector hybrid, two-hop retrieval, cited answers, refusals | recall@4 0.50 to 0.91 across 8 retrieval variants |
| [m10_chatbot](m10_chatbot) | Multi-turn chatbot over P1: follow-up rewriting, intent routing, feedback loop, FastAPI + Streamlit | routing 13/13, rewrite 6/6; 6 of 10 knowledge turns abstained |
| [m11_multiagent](m11_multiagent) | LangGraph supervisor routing between text-to-SQL and forecasting agents | routing 7/8; the miss returned NPS instead of MAPE |
| [m15_llmops](m15_llmops) | LLMOps dashboard + MCP server exposing forecasting tools + GitHub Actions CI | 216 logged calls (p50 7.6 s); MCP: 4 tools listed, 2 called |
| [m12_deploy](m12_deploy) | Dockerfile, Compose, healthcheck for the chatbot | config ready; image build and deploy are manual steps |
| [m13_spark_lab](m13_spark_lab) | 5M-row CDR ETL in PySpark vs pandas, window functions | counts and rounded revenue match; not a speedup claim |
| [m14_finetune](m14_finetune) | QLoRA experiment on a rule-generated churn-summary task | 1,500-example dataset and exact-match scorer; training pending |
| [m2_llm_eval](m2_llm_eval) | LLM-as-judge, human calibration, bootstrap CIs, perturbation tests | kappa 1.00 (n=25), 18/18 perturbations caught |
| [m3_audit_intel](m3_audit_intel) | Extraction from multi-layout PDFs: router, Pydantic, repair, abstention | 92.3% exact fields, 0 hallucinated (156 fields) |
| [m4_text2sql](m4_text2sql) | Text-to-SQL agent: schema RAG, SQL guardrail, self-repair, DuckDB | execution accuracy 10/10, 17/17 injections blocked |
| [m5_forecast_copilot](m5_forecast_copilot) | Tool-calling agent, deterministic tools, number-grounding guard | tool choice 6/6, grounded 6/6 |
| [m6_image_triage](m6_image_triage) | Defect triage: classical CV baseline, calibration (ECE), PSI drift | AUC 0.86 to 1.00, drift alarm on lighting shift |
| [m7_site_quality](m7_site_quality) | Data-quality and geo QA on a site registry | 40/40 seeded defects found, 0 false positives |
| [m8_llm_features](m8_llm_features) | Text embeddings as tabular features, paired bootstrap ablation | AUC 0.770 to 0.828, CI [+0.019, +0.096] |
| [m9_migration](m9_migration) | Code migration with behavioural equivalence tests | 4/4 migrations equivalent, rejection test works |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy settings_template.txt .env    # then add one provider key
pytest -q                          # offline, no API key needed
streamlit run workbench.py
```

`pytest` and every OFFLINE workbench page need no key. Only LIVE pages and the
LLM evaluation scripts call a provider. Responses are cached on disk in
`.cache/`, so repeated runs are free.

## Switching providers

`GEN_MODEL` is always `provider:model-id`. Change one line in `.env`, no code
edit:

```bash
GEN_MODEL=groq:llama-3.3-70b-versatile          # fast, good for demos
GEN_MODEL=openrouter:meta-llama/llama-3.3-70b-instruct:free
GEN_MODEL=local:Qwen/Qwen2.5-0.5B-Instruct      # CPU, no key, nothing leaves the PC
GEN_MODEL=ollama:llama3.2                       # local Ollama, no key
```

Any other OpenAI-compatible endpoint also works with no code change:

```bash
SOMEPROVIDER_BASE_URL=https://api.example.com/v1
SOMEPROVIDER_API_KEY=...
GEN_MODEL=someprovider:model-id
```

**A note on latency.** Free-tier reasoning models can spend thousands of hidden
tokens on a one-line answer, and free queues add retries with backoff. Measured
on the same question: 238 s, then 18 s on the next attempt, same answer. For
live demos use a fast non-reasoning model such as Groq's; expect roughly 1 to
10 s instead of up to 4 minutes.

## Regenerating data

Datasets are seeded generators, not committed files:

```powershell
python -m p1_rag_assistant.src.make_facts
python -m p1_rag_assistant.src.make_corpus
python -m p1_rag_assistant.src.index
python -m m4_text2sql.src.make_db
python -m m5_forecast_copilot.src.make_history
python -m m6_image_triage.src.make_images
python -m m7_site_quality.src.make_sites
python -m m8_llm_features.src.make_churn
python -m m3_audit_intel.src.make_pdfs
```

`m2_llm_eval` calibration needs `m2_llm_eval/data/labels.csv`: 25 rows of
human correct/incorrect labels (`id,human_correct,note`). It is not committed
here; create your own to reproduce the kappa figure.

## Honest scope

- Small golden sets. Numbers demonstrate the method, not production accuracy.
- M11's `grounded` flag means numbers overlapped the writer's inputs, not that
  the answer was factually correct.
- M13 timings are not equivalent workloads (the Spark path also collected and
  exported results), so no speedup is claimed. Spark Parquet writes fail on
  this Windows machine; the read/shuffle/aggregate path is real.
- M12 image build and cloud deploy, M13 Databricks run and M14 GPU training are
  prepared but not executed here.
- M15 logs cover successful calls only; cache hits return before logging, so
  the dashboard cannot report a cache-hit rate.
- GitHub Actions runs the offline suite and the local MCP demo. It is CI
  configuration, not continuous deployment.

## Layout

- `shared/` - LLM client (retries, rate guard, disk cache, local model support,
  pluggable providers), embeddings.
- `workbench.py` - unified Streamlit UI.
- `<project>/` - `src`, `tests`, `results`, `screenshots`, README.