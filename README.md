# Applied AI Portfolio — TelcoNova

![TelcoNova AI Workbench — integrated platform and 15 mini-project applications](web%20interface.png)

*The web interface above brings together every proof of concept in this repository.
All data is synthetic and belongs to **TelcoNova**, a fictive telecom operator —
no employer, client or proprietary data appears anywhere.*

Fifteen small projects demonstrating applied LLM and AI-engineering skills
(RAG, multi-turn chatbots, LLM evaluation, agents, LangGraph orchestration,
MCP, structured extraction, text-to-SQL, embeddings, LLMOps observability,
Docker packaging, Spark benchmarking, LoRA fine-tuning) built on a classical
data-science foundation (statistics, forecasting, calibration, drift
monitoring, data quality).

> These are portfolio proofs of concept, not production systems. The evaluation
> sets are deliberately small (6 to 156 items): numbers show that a method works,
> not benchmark-grade accuracy.

## One interface for everything

```powershell
streamlit run workbench.py
```

A single Streamlit app with a page per project: ask questions, run agents,
inspect traces, view saved evaluations. Pages are labelled **LIVE** (calls your
model) or **OFFLINE** (saved results or deterministic rules), so you can demo
without spending API quota. **Start with the RAG Assistant** — it is the
foundation for the chatbot, evaluation harness and several other projects.

## Projects

| Folder | What it shows | Recorded result (synthetic data) |
|---|---|---|
| [rag_assistant](rag_assistant) | **RAG**: chunking, embeddings, ChromaDB, BM25 + vector hybrid, two-hop retrieval, cited answers, refusals | recall@4 0.50 to 0.91 across 8 retrieval variants |
| [llm_eval](llm_eval) | LLM-as-judge, bootstrap CIs, paired variant comparison, perturbation tests, regression gate | 18/18 perturbations caught; judge scores with bootstrap CIs |
| [audit_extraction](audit_extraction) | Extraction from multi-layout PDFs: router, Pydantic, repair, abstention | 92.3% exact fields, 0 hallucinated (156 fields) |
| [text2sql](text2sql) | Text-to-SQL agent: schema RAG, SQL guardrail, self-repair, DuckDB | execution accuracy 10/10, 17/17 injections blocked |
| [forecast_copilot](forecast_copilot) | Tool-calling agent, deterministic tools, number-grounding guard | tool choice 6/6, grounded 6/6 |
| [image_triage](image_triage) | Defect triage: classical CV baseline, calibration (ECE), PSI drift | AUC 0.86 to 1.00, drift alarm on lighting shift |
| [site_quality](site_quality) | Data-quality and geo QA on a site registry | 40/40 seeded defects found, 0 false positives |
| [embedding_features](embedding_features) | Text embeddings as tabular features, paired bootstrap ablation | AUC 0.770 to 0.828, CI [+0.019, +0.096] |
| [code_migration](code_migration) | Code migration with behavioural equivalence tests | 4/4 migrations equivalent, rejection test works |
| [chatbot](chatbot) | Multi-turn chatbot over the RAG assistant: follow-up rewriting, intent routing, feedback loop, FastAPI + Streamlit | routing 13/13, rewrite 6/6; 6 of 10 knowledge turns abstained |
| [multiagent](multiagent) | LangGraph supervisor routing between text-to-SQL and forecasting agents | routing 7/8; the miss returned NPS instead of MAPE |
| [deploy](deploy) | Dockerfile, Compose, healthcheck for the chatbot | config ready; image build and deploy are manual steps |
| [spark_lab](spark_lab) | 5M-row CDR ETL in PySpark vs pandas, window functions | counts and rounded revenue match; not a speedup claim |
| [finetune](finetune) | QLoRA experiment on a rule-generated churn-summary task | 1,500-example dataset and exact-match scorer; training pending |
| [llmops](llmops) | LLMOps dashboard + MCP server exposing forecasting tools + GitHub Actions CI | 216 logged calls (p50 7.6 s); MCP: 4 tools listed, 2 called |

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
python -m rag_assistant.src.make_facts
python -m rag_assistant.src.make_corpus
python -m rag_assistant.src.index
python -m text2sql.src.make_db
python -m forecast_copilot.src.make_history
python -m image_triage.src.make_images
python -m site_quality.src.make_sites
python -m embedding_features.src.make_churn
python -m audit_extraction.src.make_pdfs
```

## Honest scope

- Small golden sets. Numbers demonstrate the method, not production accuracy.
- The multi-agent `grounded` flag means numbers overlapped the writer's inputs,
  not that the answer was factually correct.
- Spark timings are not equivalent workloads (the Spark path also collected and
  exported results), so no speedup is claimed. Spark Parquet writes fail on
  this Windows machine; the read/shuffle/aggregate path is real.
- Docker image build and cloud deploy, Databricks run and GPU training are
  prepared but not executed here.
- LLMOps logs cover successful calls only; cache hits return before logging, so
  the dashboard cannot report a cache-hit rate.
- GitHub Actions runs the offline suite and the local MCP demo. It is CI
  configuration, not continuous deployment.

## Layout

- `shared/` - LLM client (retries, rate guard, disk cache, local model support,
  pluggable providers), embeddings.
- `workbench.py` - unified Streamlit UI.
- `<project>/` - `src`, `tests`, `results`, `screenshots`, README.
