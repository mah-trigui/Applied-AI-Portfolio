# Portfolio: applied AI project module
import pathlib, chromadb
from p1_rag_assistant.src.chunking import CHUNKERS
from p1_rag_assistant.src.docs import load_docs

ROOT = pathlib.Path(__file__).resolve().parents[1]


def get_client():
    return chromadb.PersistentClient(path=str(ROOT / "chroma_db"))


def build(chunker: str):
    name = f"chunks_{chunker}"
    client = get_client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name)
    chunks = [c for doc in load_docs() for c in CHUNKERS[chunker](doc)]
    col.add(ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"doc_id": c["doc_id"], "title": c["title"], "date": c["date"], "type": c["type"]}
                       for c in chunks])
    return len(chunks)
