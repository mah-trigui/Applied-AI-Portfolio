"""Intent router: small talk / out-of-scope / knowledge-base question.

Fail-open policy: any parsing or API problem routes to "kb", because the kb
path is grounded (it can refuse safely) while a wrong "out_of_scope" would
wrongly refuse a real question.
"""
import json
from shared.llm_client import chat

INTENTS = ("kb", "smalltalk", "out_of_scope")

SYSTEM = """Classify the user message for a telecom business-support chatbot
(TelcoNova: churn, campaigns, KPIs, network sites, forecasts).
- "kb": a question about TelcoNova business data, INCLUDING short follow-ups
  that only make sense with the conversation history (e.g. "Did it work?",
  "And in April?", "What about the LARGE segment?"). When in doubt, choose "kb".
- "smalltalk": greetings, thanks, "who are you", "what can you do".
- "out_of_scope": clearly unrelated to TelcoNova business (poems, coding help,
  general knowledge, politics...).
Reply JSON only: {"intent": "kb"|"smalltalk"|"out_of_scope"}"""


def route(text: str) -> str:
    try:
        r = chat([{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": text}], temperature=0.0, json_mode=True)
        intent = json.loads(r["text"])["intent"]
        return intent if intent in INTENTS else "kb"
    except Exception:
        return "kb"
