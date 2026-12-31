"""Hybrid retrieval: BM25 + dense vectors fused by RRF, then cross-encoder rerank.

Month mentions in a question boost documents from that period. Falls back to
BM25 alone when the embedding models cannot be loaded.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

VARIANTS = ("bm25", "dense", "hybrid", "hybrid+rerank")
CANDIDATES, MAX_PER_DOC, PERIOD_BOOST = 20, 2, 3.0
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    kind: str
    month: pd.Timestamp
    text: str
    score: float = 0.0


def chunk_documents(docs: pd.DataFrame) -> list[Chunk]:
    chunks = []
    for row in docs.itertuples():
        sections = [s.strip() for s in re.split(r"\n(?=## )", row.body.strip()) if s.strip()]
        header = f"{row.title} (dated {row.month:%B %Y})"
        for n, section in enumerate(sections):
            text = f"{header}\n{section.removeprefix('## ')}"
            chunks.append(Chunk(f"{row.doc_id}#{n}", row.doc_id, row.title, row.kind, row.month, text))
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def months_in(question: str) -> set[tuple[int, int]]:
    q = question.lower()
    found = {(int(y), _MONTHS.index(m) + 1)
             for m, y in re.findall(rf"\b({'|'.join(_MONTHS)})\s+(\d{{4}})", q)}
    for quarter, year in re.findall(r"\bq([1-4])\s+(\d{4})", q):
        found |= {(int(year), 3 * int(quarter) - k) for k in (0, 1, 2)}
    return found


class Models:
    """Lazy embedding and reranking models."""

    def __init__(self, embed_name: str, rerank_name: str):
        self.embed_name, self.rerank_name = embed_name, rerank_name

    @cached_property
    def _embedder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(self.embed_name)

    @cached_property
    def _reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(self.rerank_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def rerank(self, question: str, texts: list[str]) -> np.ndarray:
        return self._reranker.predict([(question, t) for t in texts], show_progress_bar=False)


class Retriever:
    def __init__(self, docs: pd.DataFrame, models=None, cache_dir=None):
        self.chunks = chunk_documents(docs)
        self.models = models
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self.vectors = None
        self.degraded = models is None
        if models is not None:
            try:
                self.vectors = self._load_vectors(cache_dir)
            except OSError:
                self.degraded = True

    def _load_vectors(self, cache_dir):
        texts = [c.text for c in self.chunks]
        digest = hashlib.sha256(json.dumps([self.models.embed_name, texts]).encode()).hexdigest()[:16]
        path = cache_dir / f"vectors-{digest}.npy" if cache_dir else None
        if path and path.exists():
            return np.load(path)
        vectors = self.models.embed(texts)
        if path:
            np.save(path, vectors)
        return vectors

    def _rankings(self, question: str, variant: str) -> list[np.ndarray]:
        rankings = []
        if variant != "dense" or self.vectors is None:
            rankings.append(np.argsort(-self.bm25.get_scores(tokenize(question)), kind="stable"))
        if variant != "bm25" and self.vectors is not None:
            rankings.append(np.argsort(-(self.vectors @ self.models.embed([question])[0]), kind="stable"))
        return rankings

    def search(self, question: str, k: int = 5, variant: str = "hybrid+rerank") -> list[Chunk]:
        fused = np.zeros(len(self.chunks))
        for ranking in self._rankings(question, variant):
            fused[ranking] += 1 / (60 + np.arange(len(ranking)))
        periods = months_in(question)
        if periods and variant.startswith("hybrid"):
            match = np.array([(c.month.year, c.month.month) in periods for c in self.chunks])
            fused[match] += 0.03
        candidates = np.argsort(-fused, kind="stable")[:max(k, CANDIDATES)]
        scores = fused[candidates]
        if variant == "hybrid+rerank" and not self.degraded:
            scores = np.asarray(self.models.rerank(question, [self.chunks[i].text for i in candidates]), float)
            if periods:  # keep the period preference after reranking
                scores = scores + np.array([PERIOD_BOOST if (self.chunks[i].month.year, self.chunks[i].month.month)
                                            in periods else 0.0 for i in candidates])
        results, per_doc = [], {}
        for i in np.argsort(-scores, kind="stable"):
            chunk = self.chunks[candidates[i]]
            if per_doc.get(chunk.doc_id, 0) < MAX_PER_DOC:  # keep the context diverse
                per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
                results.append(Chunk(**{**chunk.__dict__, "score": float(scores[i])}))
            if len(results) == k:
                break
        return results
