# Applied AI Portfolio | rag_assistant | answer (synthetic TelcoNova data)

import re
import time
from shared.llm_client import chat
from rag_assistant.src.retrieve import search

REFUSAL = "I don't know based on the available documents."
SYSTEM = f"""You are the TelcoNova Business retention knowledge assistant.
Rules:
1. Answer ONLY with facts found in the provided context. Never use outside knowledge.
2. Cite every fact with the document id in square brackets, for example [RPT-2025-03].
3. For numbers, copy them exactly as written in the context, with their unit.
4. If the context does not contain the answer, reply exactly: {REFUSAL}
5. Be concise: at most 3 sentences."""


def build_context(chunks):
    return "\n\n".join(f"[{c['doc_id']}] {c['text']}" for c in chunks)


def verify_answer(answer, chunks):
    """Flag citations and numbers not supported by retrieved evidence."""
    evidence = " ".join(c["text"] for c in chunks)
    allowed = {c["doc_id"] for c in chunks}
    cited = set(re.findall(r"\[([A-Z]+-[A-Za-z0-9\-]+)\]", answer))
    answer_numbers = set(re.findall(r"(?<![\w.-])\d+(?:\.\d+)?%?|(?:EUR )?\d+(?:,\d{3})*(?:\.\d+)?",
                                    answer))
    evidence_numbers = set(re.findall(r"(?<![\w.-])\d+(?:\.\d+)?%?|(?:EUR )?\d+(?:,\d{3})*(?:\.\d+)?",
                                      evidence))
    unknown_citations = sorted(cited - allowed)
    unsupported_numbers = sorted(n for n in answer_numbers if n not in evidence_numbers)
    return unknown_citations, unsupported_numbers


def answer(question: str, variant: str, model=None) -> dict:
    start_s = time.time()
    chunks = search(question, variant)
    prompt_msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"}]
    got = chat(prompt_msgs, model=model)
    cited = sorted(set(re.findall(r"\[([A-Z]+-[A-Za-z0-9\-]+)\]", got["text"])))
    unknown_citations, unsupported_numbers = verify_answer(got["text"], chunks)
    return dict(question=question, answer=got["text"].strip(), cited=cited, chunks=chunks, variant=variant,
                latency_s=round(time.time() - start_s, 2), prompt_tokens=got["prompt_tokens"],
                completion_tokens=got["completion_tokens"], cached=got["cached"],
                unknown_citations=unknown_citations, unsupported_numbers=unsupported_numbers)
