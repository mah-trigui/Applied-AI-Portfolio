# 🕸️ Multi-Agent Analyst Team with LangGraph (POC)

A **LangGraph** supervisor routes business questions between two specialist
agents that already exist in this repo:

- **SQL agent** = the M4 text-to-SQL system (schema RAG, SQL guardrail, self-repair, DuckDB)
- **Forecast agent** = the M5 tool-calling planning agent (deterministic tools, number grounding)

```
START -> supervisor (LLM router: sql | forecast | both)
          ├─ sql ────────► sql_agent ─────────────────► writer -> END
          ├─ forecast ─────────────────────► forecast_agent -> writer -> END
          └─ both ───────► sql_agent ──► forecast_agent ──► writer -> END
                                            (SQL rows passed as context)
```

The writer checks for numeric overlap with specialist outputs. This heuristic
cannot tell whether a number answers the question or uses the right units.

> ⚠️ Honest scope: each "agent" is a specialised sub-system (own prompt,
> tools, guardrails) orchestrated by LangGraph — not separate models.
> Synthetic TelcoNova data, free-tier LLM, small golden set (8 questions).

## What each piece demonstrates

| Concept | Where |
|---|---|
| LangGraph `StateGraph`, conditional edges | `src/graph.py` |
| Supervisor routing (LLM, JSON, fail-open to sql) | `supervisor_node` |
| Agent composition (one agent's output feeds the next) | `both` path |
| Guardrails preserved inside agents | reuses M4 `guard()` + M5 grounding |
| Final-answer number grounding | `writer_node` |
| Eval: routing accuracy + grounding rate | `src/eval.py` |

## Usage

First prepare the synthetic SQL database and planning history per the root README.

```bash
python -m m11_multiagent.src.make_golden   # golden set (no API)
python -m m11_multiagent.demo              # one question, full trace (LLM)
python -m m11_multiagent.src.eval          # 8-question eval (LLM)
python -m pytest m11_multiagent/tests -q
```

`results/graph.mmd` contains the LangGraph Mermaid definition.

## Evaluation (live, run on free-tier LLM)

`python -m m11_multiagent.src.eval` — 8 questions, results in
`results/eval_turns.csv` (routing, truncated replies and traces).
Cache misses can use provider quota.

| Metric | Result |
|---|---|
| Supervisor routing | **7/8 = 88%** |
| Non-empty outputs | 8/8 |

The router sent q03 (forecast accuracy) to SQL and the answer described
NPS instead of MAPE. This was wrong. The q04 specialist flagged its own
output; q05 did not resolve the churn question. The archived `grounded`
field describes the original writer-only numeric check, not factual accuracy.
The original `facts_ok` field was a substring check with no required terms
for seven questions. It is not evidence of correctness. The current evaluator
leaves untested term checks blank and the writer also propagates specialist
failures. No new live score is claimed for those changes.

`python -m m11_multiagent.make_screenshot` produces
`screenshots/01_multiagent_run.png` (illustrative model outputs from a
separate demo, not verified answers). The small routing set includes
examples seen by the SQL agent and is not an independent benchmark.
