# 📈 Planning & Forecast Copilot — Tool-Calling Agent

A construction-planning assistant for a **fictive** telecom operator: asks are
answered through **deterministic tools** over 12 months x 5 regions of planning
history (planned vs actual spans, hours, crews, delay reasons). The LLM only
chooses tools and phrases results — **it never computes a number**.

> ⚠️ Synthetic data (`src/make_history.py`), seeded and deterministic.

## Architecture

```
question ─► agent loop (max 6 turns)
   model replies ONE JSON object: {"tool": ..., "args": ...}  or  {"answer": ...}
   ├─ unknown tool / bad args ─► error fed back, model retries
   └─ answer ─► GROUNDING CHECK: every number in the answer must appear in a
                tool result; one rejection + nudge, then recorded as ungrounded
tools: forecast_accuracy · estimate_hours · capacity_gap · top_delay_reasons
```

## What this demonstrates

1. **Agent loop with tool calling** — JSON protocol, error feedback, turn cap;
   the same pattern as LangGraph-style agents, written from scratch so every
   step is explainable.
2. **Grounded answering as a guardrail** — the forecasting domain makes
   invented numbers expensive; the check rejects answers citing numbers no
   tool returned, and the eval measures how often the nudge was needed.
3. **A real data lesson in the generator** — history is built with systematic
   optimism bias (actual hours > plan); a good copilot must surface it via
   `forecast_accuracy`'s positive bias, not average it away.
4. **Rule-based agent evaluation** — expected-tool checks + groundedness
   scoring need no LLM judge: cheap, deterministic, CI-friendly.

## Usage

```bash
python -m m5_forecast_copilot.src.make_history   # data (no API)
python -m m5_forecast_copilot.src.eval_agent     # 6-question agent eval (API)
pytest m5_forecast_copilot/tests -q              # 10 tests, no API
```

## Results (measured)

**Tool-choice accuracy: 6/6 (1.000) · grounded answers: 6/6 (1.000) · mean turns: 1.17.**
The agent picked the right tool for every golden question and every final
answer's numbers traced back to a tool result — the grounding guardrail never
had to fire (it is unit-tested separately). Mean 1.17 turns shows the JSON
protocol is efficient: nearly every question resolved in one tool call.

See `results/agent_eval.csv` for per-question traces.

## CV description

> **Planning copilot with tool-calling agent (POC)** — LLM agent over telecom
> construction history: JSON tool protocol with error-feedback retry loop,
> deterministic forecasting tools (MAPE, hour estimation, capacity gap),
> number-grounding guardrail that rejects answers citing numbers absent from
> tool results, and rule-based agent evaluation (tool-choice accuracy,
> groundedness rate).
> Keywords: AI agents, tool calling, agent loop, guardrails, grounded
> generation, agent evaluation, forecasting.

## Screenshot

![Agent evaluation: tool choice and number grounding](screenshots/01_agent_eval.png)

