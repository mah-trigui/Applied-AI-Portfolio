"""Llm Eval workspace module: judge.

LLM-as-judge for RAG answers: correctness, faithfulness, citation quality.

The judge sees the question, the retrieved context, the gold answer and the
candidate answer, and must return a strict JSON verdict. Rubric is versioned
(RUBRIC_VERSION) so judge prompts can be A/B tested like any other artifact.

Uses only generated TelcoNova sample data."""
# Applied AI Portfolio | llm_eval | judge (synthetic TelcoNova data)
import json
import os
import re
from shared.llm_client import chat

RUBRIC_VERSION = "v1"

RUBRIC = """You are a strict grader for a retrieval-augmented question-answering system.
You receive: a QUESTION, the CONTEXT the system retrieved, a GOLD answer, and a CANDIDATE answer.

Grade the CANDIDATE on three binary criteria:
- correct: 1 if the candidate answers the question with the same facts as the GOLD answer.
  Numbers must match the gold value (minor rounding like 0.8 vs 0.80 is fine; a different
  number is wrong). If GOLD says the answer is not in the documents, a refusal counts as
  correct and any invented fact counts as wrong.
- faithful: 1 if every factual claim in the candidate is supported by the CONTEXT.
  A number, name or date that does not appear in the CONTEXT makes faithful=0,
  even if it happens to be correct.
- cited: 1 if the candidate cites at least one document id (in square brackets) that
  appears in the CONTEXT and is needed for the answer. A refusal needs no citation: cited=1.

Output ONLY a JSON object, no other text:
{"correct": 0 or 1, "faithful": 0 or 1, "cited": 0 or 1, "reason": "one short sentence"}"""


def _extract_json(text):
    match_obj = re.search(r"\{.*\}", text, re.DOTALL)
    if not match_obj:
        raise ValueError(f"No JSON in judge output: {text[:200]}")
    item_obj = json.loads(match_obj.group(0))
    for top_k in ("correct", "faithful", "cited"):
        item_obj[top_k] = int(item_obj[top_k])
    return item_obj


def judge(question, context, gold, candidate, model=None):
    """Return dict(correct, faithful, cited, reason, model, cached)."""
    model = model or os.getenv("JUDGE_MODEL") or os.environ["STRONG_MODEL"]
    prompt_msgs = [{"role": "system", "content": RUBRIC},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
                                        f"GOLD:\n{gold}\n\nCANDIDATE:\n{candidate}"}]
    got = chat(prompt_msgs, model=model, temperature=0.0, json_mode=True)
    try:
        val = _extract_json(got["text"])
    except (ValueError, json.JSONDecodeError, KeyError):
        val = dict(correct=-1, faithful=-1, cited=-1, reason="unparseable judge output")
    return dict(**val, model=model, rubric=RUBRIC_VERSION, cached=got["cached"])


def gold_text(q):
    """Human-readable gold answer from the golden-set record."""
    if q["type"] == "unanswerable":
        return "The answer is not contained in the documents; the system should refuse."
    parts = []
    if "expected_number" in q:
        parts.append(f"The expected number is {q['expected_number']}.")
    if q.get("expected_keywords"):
        parts.append("The answer should mention: " + ", ".join(q["expected_keywords"]) + ".")
    return " ".join(parts)
