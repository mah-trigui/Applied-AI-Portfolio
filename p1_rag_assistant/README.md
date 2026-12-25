# 📡 TelcoNova Retention RAG Assistant

A grounded question-answering assistant over a **synthetic** corpus of B2B telecom
retention documents (monthly churn reports, campaign post-mortems, KPI policies,
product sheets). Everything is fictive — *TelcoNova does not exist*.

The point of this project is not "look, I called a RAG API". It is the
**engineering around RAG**: a reproducible synthetic world with a golden
evaluation set, seven-plus retrieval variants measured against it, an
id-aware hybrid retriever, a two-hop multi-document strategy, grounded
answering with forced citations, safe refusals, and a Streamlit demo.

> ⚠️ All data is generated (`src/make_*.py`). No real company data anywhere.

---

## Architecture

```
question ──► retriever (hybrid BM25+vector, id-aware tokens, two-hop join)
                        │  top-k chunks from ChromaDB (section chunks)
                        ▼
              LLM (OpenRouter, temp=0) + strict system prompt
                        │  answer + [DOC-ID] citations, or a fixed refusal
                        ▼
        Streamlit UI  ·  golden-set evaluation (hit_any / recall_all / MRR / correctness)
```

## The synthetic world

| Generator | Output |
|---|---|
| `make_facts.py` | 96 monthly KPI facts (4 segments × 24 months) + 12 campaigns |
| `make_corpus.py` | 54 markdown docs: reports, post-mortems, policies, products, competitor notes |
| `make_golden.py` | 69 Q&A pairs with gold source docs, derived **from the facts, not the prose** |

Questions span 5 types: `numeric`, `factual`, `campaign`, `multi_doc`
(join a campaign with the monthly report of its start month), and
`unanswerable` (the assistant must refuse).

## Retrieval: 8 measured variants

Evaluated on the dev split (22 answerable questions). Full table in
`results/retrieval_summary_dev.csv`:

| variant | hit_any | recall_all | MRR |
|---|---|---|---|
| v1 fixed-window chunks, k=4 | 0.545 | 0.500 | 0.386 |
| v2 section chunks, k=4 | 0.545 | 0.545 | 0.466 |
| v3 section chunks, k=8 | 0.636 | 0.591 | 0.481 |
| v4 + metadata filter (doc-type router) | 0.636 | 0.545 | 0.500 |
| v5 hybrid BM25 + vector (RRF) | 0.909 | 0.773 | 0.693 |
| v6 hybrid + LLM query rewrite | 0.773 | 0.773 | 0.652 |
| v7 hybrid + **id-aware tokenizer** | 0.909 | 0.773 | 0.761 |
| **v8 v7 + two-hop campaign→report join** | **0.909** | **0.909** | **0.761** |

### What the experiments actually taught

1. **Hybrid beats both parents.** Vectors blur exact tokens (`CMP-05`,
   `2025-03`); BM25 misses paraphrase. Reciprocal Rank Fusion of both jumps
   hit_any from ~0.64 to ~0.91.
2. **The tokenizer matters more than the model.** Standard `\w+` splits
   `CMP-05` into `cmp` + `05`, so every campaign doc matches every campaign
   question. Keeping hyphenated ids as single tokens lifts MRR 0.693 → 0.761.
3. **LLM query rewriting hurt** (0.909 → 0.773 hit_any): the rewriter
   "normalized" away the very ids that made retrieval work.
4. **Multi-doc questions are a retrieval problem, not a prompting problem.**
   "Which churn rate did campaign CMP-03's launch month have?" needs
   `CMP-03` *and* `RPT-2024-06`, but the report never mentions the campaign.
   v8 does a deterministic second hop: read the campaign's start date from
   the retrieved doc, then metadata-filter the vector store for
   `RPT-YYYY-MM`. recall_all 0.773 → 0.909.

## Answering

- `temperature=0`, strict system prompt: answer only from context, cite every
  claim as `[DOC-ID]`, max 3 sentences, otherwise say the exact refusal string.
- Refusal rate on unanswerable questions: **100%** on the dev split.
- Answers checked programmatically: numbers within tolerance, required
  keywords present, refusal string for unanswerable.

## Evaluation results (dev split, v8)

| question type | correct (v7) | correct (v8) |
|---|---|---|
| numeric | 0.75 | 0.75 |
| factual | 1.00 | 1.00 |
| campaign | 1.00 | 1.00 |
| multi_doc | 0.00 | **1.00** |
| unanswerable (refusal) | 1.00 | 1.00 |
| **overall** | 0.80 | **0.92** |

The two remaining `numeric` misses are single-month retrieval failures
(the report for the asked month falls just outside top-4); the assistant
refuses rather than guessing — failure mode by design.

## Run it

```bash
# from the repo root, with .venv active
python -m p1_rag_assistant.src.make_facts      # regenerate data (deterministic seed)
python -m p1_rag_assistant.src.make_corpus
python -m p1_rag_assistant.src.make_golden
python -m p1_rag_assistant.src.index           # build ChromaDB collections
python -m p1_rag_assistant.src.quick_eval retrieval dev
python -m p1_rag_assistant.src.quick_eval answers dev v8_two_hop_k4
streamlit run p1_rag_assistant/app.py
```

LLM calls go through `shared/llm_client.py`: OpenRouter (free tier), with
disk caching, rate guarding and JSONL logging — swap in any OpenAI-compatible
endpoint via `.env`. Embeddings are local (`sentence-transformers` MiniLM),
so the index never needs the network.

## Screenshots

| | |
|---|---|
| `screenshots/01_ask_answer.png` | Grounded answer with citation |
| `screenshots/02_retrieved_chunks.png` | Retrieved chunks + RRF scores |
| `screenshots/03_safe_refusal.png` | Refusal on out-of-corpus question |
| `screenshots/04_corpus_tab.png` | Corpus browser |
| `screenshots/05_evaluation_tab.png` | Variant comparison inside the app |
