# --- rag_assistant / test_data ----------------------------------

import json
import pathlib
RAG_ROOT = pathlib.Path(__file__).resolve().parents[1]


def load():
    return [json.loads(l) for l in (RAG_ROOT / "data" / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()]


def test_gold_docs_exist():
    ids = {p.stem for p in (RAG_ROOT / "data" / "corpus").glob("*.md")}
    for ask in load():
        assert set(ask["source_doc_ids"]) <= ids, ask["id"]


def test_no_duplicate_questions():
    questions = [q["question"] for q in load()]
    assert len(questions) == len(set(questions))


def test_splits_exist():
    assert {q["split"] for q in load()} == {"dev", "test"}
