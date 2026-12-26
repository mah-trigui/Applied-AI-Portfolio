# Portfolio code: rag_assistant/src/index.py

import chromadb
import pathlib
from shared.embeddings import embed
from rag_assistant.src.docs import load_docs
from rag_assistant.src.chunking import CHUNKERS

CHROMA = pathlib.Path(__file__).resolve().parents[1] / "chroma_db"


def get_client():
    return chromadb.PersistentClient(path=str(CHROMA))


def build(chunker: str):
    client = get_client()
    label = f"chunks_{chunker}"
    try:
        client.delete_collection(label)
    except Exception:
        pass
    col = client.create_collection(label, metadata={"hnsw:space": "cosine"})
    chunks = [c for d in load_docs() for c in CHUNKERS[chunker](d)]
    for idx in range(0, len(chunks), 64):
        rhs = chunks[idx:idx + 64]
        col.add(ids=[c["chunk_id"] for c in rhs], documents=[c["text"] for c in rhs],
                embeddings=embed([c["text"] for c in rhs]),
                metadatas=[{k: c[k] for k in ("doc_id", "title", "date", "type")} for c in rhs])
    return len(chunks)


if __name__ == "__main__":
    for name in CHUNKERS:
        print(name, build(name))
