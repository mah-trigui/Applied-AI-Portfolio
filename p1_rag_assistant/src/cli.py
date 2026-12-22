# Portfolio: applied AI project module
import sys
from p1_rag_assistant.src.answer import answer

q = " ".join(sys.argv[1:])
r = answer(q, "v2_sections_k4")
print(r["answer"], "\nCited:", r["cited"], "\nRetrieved:", [c["doc_id"] for c in r["chunks"]])
