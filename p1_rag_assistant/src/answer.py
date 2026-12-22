# Portfolio: applied AI project module
import re
import time

from shared.llm_client import chat
from p1_rag_assistant.src.retrieve import search

REFUSAL = "I don't know based on the available documents."
SYSTEM = f"""You are the TelcoNova Business retention knowledge assistant.
Rules:
1. Use only facts present in the provided context. Do not rely on outside knowledge.
2. Cite every fact with its document id in square brackets, for example [RPT-2025-03].
3. Copy numbers exactly as written in the context, including units.
4. If the answer is not in the context, reply with exactly: {REFUSAL}
5. Keep the answer short (max 3 sentences)."""


def build_context(chunks):
    return "\n\n".join(f"[{chunk['doc_id']}] {chunk['text']}" for chunk in chunks)


def answer(question: str, variant: str, model=None) -> dict:
    started = time.time()
    chunks = search(question, variant)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"},
    ]
    response = chat(messages, model=model)
    cited_ids = sorted(set(re.findall(r"\[([A-Z]+-[A-Za-z0-9\-]+)\]", response["text"])))
    return {
        "question": question,
        "answer": response["text"].strip(),
        "cited": cited_ids,
        "chunks": chunks,
        "variant": variant,
        "latency_s": round(time.time() - started, 2),
        "prompt_tokens": response["prompt_tokens"],
        "completion_tokens": response["completion_tokens"],
        "cached": response["cached"],
    }
