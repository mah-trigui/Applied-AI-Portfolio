# Portfolio: applied AI project module
import pathlib

CORPUS = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus"


def load_docs() -> list[dict]:
    docs = []
    for p in sorted(CORPUS.glob("*.md")):
        head, body = p.read_text(encoding="utf-8").split("\n\n", 1)
        meta = dict(line.split(": ", 1) for line in head.splitlines())
        docs.append({**meta, "body": body.strip()})
    return docs
