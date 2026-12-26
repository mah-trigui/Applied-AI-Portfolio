# Portfolio code: rag_assistant/src/manual_checks.py

from rag_assistant.src.answer import answer

QS = [
    "What was the logo churn rate for SME accounts in March 2025?",
    "What is the maximum discount an account manager can approve alone?",
    "What uplift in percentage points did campaign CMP-05 achieve?",
    "What was the logo churn rate for Wholesale Carrier accounts in the month campaign CMP-04 started?",
    "What is the monthly price of the competitor SD-WAN offer?",
]

out = ["# Manual checks (C5)\n"]
for v in ["v2_sections_k4", "v5_hybrid_k4"]:
    out.append(f"\n## {v}\n")
    for q in QS:
        r = answer(q, v)
        ids = [c["doc_id"] for c in r["chunks"]]
        line = f"- Q: {q}\n  - A: {r['answer']}\n  - cited: {r['cited']}; retrieved: {ids}; {r['latency_s']}s\n"
        print(line)
        out.append(line)
open("rag_assistant/results/manual_checks.md", "w", encoding="utf-8").write("".join(out))
