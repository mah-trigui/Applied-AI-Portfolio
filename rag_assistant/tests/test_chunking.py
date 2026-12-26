# --- rag_assistant / test_chunking ------------------------------

from rag_assistant.src.docs import load_docs
from rag_assistant.src.chunking import CHUNKERS


def test_chunkers_cover_all_docs():
    docs = load_docs()
    for fn in CHUNKERS.values():
        chunks = [c for d in docs for c in fn(d)]
        assert {c["doc_id"] for c in chunks} == {d["doc_id"] for d in docs}
        assert all(c["text"].strip() for c in chunks)


def test_sections_have_title_prefix():
    doc = [x for x in load_docs() if x["doc_id"] == "RPT-2025-03"][0]
    assert all(c["text"].startswith(doc["title"]) for c in CHUNKERS["sections"](doc))
