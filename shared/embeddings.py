# Portfolio code: shared/embeddings.py

from functools import lru_cache


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts) -> list[list[float]]:
    return _model().encode(list(texts), normalize_embeddings=True, show_progress_bar=False).tolist()
