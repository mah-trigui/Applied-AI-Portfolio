import pathlib, chromadb
from shared.embeddings import embed
from p1_rag_assistant.src.docs import load_docs
from p1_rag_assistant.src.chunking import CHUNKERS

CHROMA = pathlib.Path(__file__).resolve().parents[1] / "chroma_db"


def get_client():
    return chromadb.PersistentClient(path=str(CHROMA))


def build(chunker: str):
    client = get_client()
    name = f"chunks_{chunker}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    chunks = [c for d in load_docs() for c in CHUNKERS[chunker](d)]
    for i in range(0, len(chunks), 64):
        b = chunks[i:i + 64]
        col.add(ids=[c["chunk_id"] for c in b], documents=[c["text"] for c in b],
                embeddings=embed([c["text"] for c in b]),
                metadatas=[{k: c[k] for k in ("doc_id", "title", "date", "type")} for c in b])
    return len(chunks)


if __name__ == "__main__":
    for name in CHUNKERS:
        print(name, build(name))
