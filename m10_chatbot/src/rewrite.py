"""Follow-up rewriting: turn an elliptical follow-up into a standalone question.

'What was the SME churn in March?' -> 'and in the South?' becomes
'What was the SME churn in the South region in March 2025?'

The LLM output is validated: empty or unchanged-echo rewrites fall back to the
raw question, so a bad rewrite can never silently break retrieval.
"""
import json
from shared.llm_client import chat

SYSTEM = """You rewrite a chat follow-up into ONE standalone question that can be
searched in a knowledge base without the conversation history.
Rules:
- Keep the original intent; carry over entities (segment, month, region, campaign id) from history when the follow-up refers to them.
- Use the knowledge-base vocabulary: "logo churn rate" (not "churn rate"), "segment" (SME, LARGE, Public Sector, Wholesale Carrier), month as "June 2025", regions North/South/Center/Coastal, campaign ids like CMP-05.
- If the message is already standalone, return it unchanged.
- Reply with JSON only: {"question": "..."}"""


def _history_text(history):
    return "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])


def rewrite(question: str, history) -> dict:
    """Return {"question": standalone, "rewritten": bool}."""
    if not history:
        return {"question": question, "rewritten": False}
    r = chat(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"History:\n{_history_text(history)}\n\n"
                                     f"Follow-up: {question}\n\nStandalone question:"}],
        temperature=0.0, json_mode=True)
    try:
        out = json.loads(r["text"])["question"].strip()
    except Exception:
        out = ""
    # validation / fallback
    if not out or out.lower() == question.lower():
        return {"question": question, "rewritten": False}
    return {"question": out, "rewritten": True}
