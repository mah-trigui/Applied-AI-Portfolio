import re


def _meta(doc, n, text):
    return dict(text=text, doc_id=doc["doc_id"], title=doc["title"], date=doc["date"],
                type=doc["type"], chunk_id=f"{doc['doc_id']}#{n}")


def chunk_fixed(doc, size=500, overlap=50):
    """Baseline: raw character windows, no title in the text."""
    t, step = doc["body"], size - overlap
    pieces = [t[i:i + size] for i in range(0, len(t), step)]
    return [_meta(doc, n, p) for n, p in enumerate(pieces) if p.strip()]


def chunk_sections(doc):
    """Split on markdown '## ' headings and prefix each chunk with the document title and date."""
    parts = [p.strip() for p in re.split(r"\n(?=## )", doc["body"]) if p.strip()]
    return [_meta(doc, n, f"{doc['title']} ({doc['date']})\n{p}") for n, p in enumerate(parts)]


CHUNKERS = {"fixed": chunk_fixed, "sections": chunk_sections}
