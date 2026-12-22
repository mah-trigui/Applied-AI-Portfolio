# Portfolio: applied AI project module
import re


def _meta(doc, index, text):
    return {
        "text": text,
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "date": doc["date"],
        "type": doc["type"],
        "chunk_id": f"{doc['doc_id']}#{index}",
    }


def chunk_fixed(doc, size=500, overlap=50):
    """Baseline splitter: fixed-size character windows with overlap."""
    body = doc["body"]
    step = size - overlap
    windows = [body[i:i + size] for i in range(0, len(body), step)]
    return [_meta(doc, idx, window) for idx, window in enumerate(windows) if window.strip()]


def chunk_sections(doc):
    """Section splitter: break on markdown '## ' headings and keep title/date context."""
    sections = [part.strip() for part in re.split(r"\n(?=## )", doc["body"]) if part.strip()]
    chunks = []
    for idx, section in enumerate(sections):
        chunks.append(_meta(doc, idx, f"{doc['title']} ({doc['date']})\n{section}"))
    return chunks


CHUNKERS = {"fixed": chunk_fixed, "sections": chunk_sections}
