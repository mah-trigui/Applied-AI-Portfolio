# Portfolio: applied AI project module
import json, pathlib
P1 = pathlib.Path(__file__).resolve().parents[1]


def load():
    return [json.loads(l) for l in (P1 / "data" / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()]


def test_gold_docs_exist():
    ids = {p.stem for p in (P1 / "data" / "corpus").glob("*.md")}
    for q in load():
        assert set(q["source_doc_ids"]) <= ids, q["id"]


def test_no_duplicate_questions():
    qs = [q["question"] for q in load()]
    assert len(qs) == len(set(qs))


def test_splits_exist():
    assert {q["split"] for q in load()} == {"dev", "test"}
