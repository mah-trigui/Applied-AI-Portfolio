# --- rag_assistant / retrieve -----------------------------------

import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from shared.embeddings import embed
from shared.llm_client import chat
from rag_assistant.src.index import get_client

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"


@lru_cache(maxsize=None)
def _chunk_collection(chunker):
    return get_client().get_collection(f"chunks_{chunker}")


def _termize(text, idtok):
    base = re.findall(r"\w+", text.lower())
    if not idtok:
        return base
    return base + re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", text.lower())  # keep ids like cmp-05 whole


@lru_cache(maxsize=None)
def _lexical_ranker(chunker, idtok=False):
    raw_data = _chunk_collection(chunker).get(include=["documents", "metadatas"])
    return BM25Okapi([_termize(d, idtok) for d in raw_data["documents"]]), raw_data


def infer_filter(q: str):
    """Rule-based router on document type (variant v4)."""
    is_month = re.search(rf"\b({MONTHS})\b\s+\d{{4}}", q.lower()) is not None
    is_camp = "campaign" in q.lower() or "cmp-" in q.lower()
    if is_month and not is_camp:
        return {"type": "monthly_report"}
    if is_camp and not is_month:
        return {"type": "campaign_postmortem"}
    return None


def rewrite_query(q: str) -> str:
    msg = [{"role": "system", "content":
            "Rewrite the user question as a short keyword-rich search query for a B2B telecom document search. "
            "Keep ids (like CMP-04), months, years, segment names and KPI names unchanged. Output only the query."},
           {"role": "user", "content": q}]
    return chat(msg)["text"].strip() or q


def vector_search(q, chunker, k, where=None):
    hit = _chunk_collection(chunker).query(query_embeddings=embed([q]), n_results=k, where=where)
    return [dict(chunk_id=i, text=d, score=round(1 - dist, 4), **m)
            for i, d, dist, m in zip(hit["ids"][0], hit["documents"][0], hit["distances"][0], hit["metadatas"][0])]


def _rrf_fuse(bm_ids, vec_hits, rrf_k):
    """Reciprocal-rank fusion of two ranked chunk-id lists."""
    ranked = list(bm_ids) + [cell["chunk_id"] for cell in vec_hits]
    fused = {}
    for rank, chunk_id in enumerate(ranked):
        fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (rrf_k + rank)
    return fused


def hybrid_search(q, chunker, k, pool=20, rrf_k=60, idtok=False):
    bm25, payload_data = _lexical_ranker(chunker, idtok)
    scores = bm25.get_scores(_termize(q, idtok))
    bm_rank = sorted(range(len(scores)), key=lambda i: -scores[i])[:pool]
    bm_ids = [payload_data["ids"][i] for i in bm_rank]
    vec = vector_search(q, chunker, pool)
    fused = _rrf_fuse(bm_ids, vec, rrf_k)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    by_id = {payload_data["ids"][i]: i for i in range(len(payload_data["ids"]))}
    return [dict(chunk_id=c, text=payload_data["documents"][by_id[c]], score=round(fused[c], 4), **payload_data["metadatas"][by_id[c]])
            for c in top]


def _unique_chunks(chunks, limit):
    """Keep first occurrence of each chunk id, capped at limit."""
    seen, kept = set(), []
    for chunk in chunks:
        if chunk["chunk_id"] not in seen:
            seen.add(chunk["chunk_id"])
            kept.append(chunk)
    return kept[:limit]


def two_hop(question, chunker, k, idtok=True):
    """Multi-hop retrieval for 'the month campaign CMP-XX started' style questions.

    Hop 1: normal hybrid search (finds the campaign doc via its id token).
    Hop 2: read the campaign doc's start date, derive the monthly-report id
    (RPT-YYYY-MM) for that month and fetch its chunks with a metadata filter.
    """
    hops = hybrid_search(question, chunker, k, idtok=idtok)
    match_obj = re.search(r"cmp-\d+", question.lower())
    if not match_obj:
        return hops
    camp_id = match_obj.group(0).upper()
    camp = next((c for c in hops if c["doc_id"] == camp_id), None)
    if camp is None:  # campaign not in top-k: try a targeted fetch
        got = _chunk_collection(chunker).get(where={"doc_id": camp_id}, include=["metadatas"])
        if not got["ids"]:
            return hops
        date = got["metadatas"][0]["date"]
    else:
        date = camp["date"]
    rpt_id = "RPT-" + date[:7].replace("-", "-")  # 2024-06-01 -> RPT-2024-06
    extra = _chunk_collection(chunker).get(where={"doc_id": rpt_id}, include=["documents", "metadatas"])
    joined = [dict(chunk_id=i, text=d, score=99.0, **mt)
              for i, d, mt in zip(extra["ids"], extra["documents"], extra["metadatas"])]
    # keep only the section of the report matching the segment named in the question
    seg = next((s for s in ("SME", "Large Enterprise", "Public Sector", "Wholesale Carrier")
                if s.lower() in question.lower()), None)
    if seg:
        kept = [c for c in joined if f"## {seg}" in c["text"]]
        joined = kept or joined
    # keep campaign chunks + joined report, capped at k+2
    return _unique_chunks(hops + joined, k + 2)


@lru_cache(maxsize=1)
def _cross_encoder():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    except Exception:
        return None


def reranked_hybrid_search(question, chunker, k, pool=20, idtok=True):
    """Hybrid retrieval followed by cross-encoder reranking and document diversity."""
    candidates = hybrid_search(question, chunker, pool, idtok=idtok)
    reranker = _cross_encoder()
    if reranker is None:
        return candidates[:k]
    scores = reranker.predict([(question, item["text"]) for item in candidates],
                              show_progress_bar=False)
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    kept, seen = [], set()
    for item, score in ranked:
        doc_id = item["doc_id"]
        if seen.intersection([doc_id]) and sum(c["doc_id"] == doc_id for c in kept) >= 2:
            continue
        seen.add(doc_id)
        kept.append(dict(item, score=round(float(score), 4)))
        if len(kept) == k:
            break
    return kept


VARIANTS = {
    "v1_fixed_k4": dict(chunker="fixed", k=4),
    "v2_sections_k4": dict(chunker="sections", k=4),
    "v3_sections_k2": dict(chunker="sections", k=2),
    "v3_sections_k8": dict(chunker="sections", k=8),
    "v4_filter_k4": dict(chunker="sections", k=4, use_filter=True),
    "v5_hybrid_k4": dict(chunker="sections", k=4, hybrid=True),
    "v6_hybrid_rewrite_k4": dict(chunker="sections", k=4, hybrid=True, rewrite=True),
    "v7_hybrid_idtok_k4": dict(chunker="sections", k=4, hybrid=True, idtok=True),
    "v8_two_hop_k4": dict(chunker="sections", k=4, two_hop=True),
    "v9_hybrid_rerank_k4": dict(chunker="sections", k=4, hybrid=True, idtok=True, rerank=True),
}


def search(question: str, variant: str):
    cfg = VARIANTS[variant]
    ask = rewrite_query(question) if cfg.get("rewrite") else question
    if cfg.get("rerank"):
        return reranked_hybrid_search(ask, cfg["chunker"], cfg["k"], idtok=cfg.get("idtok", False))
    if cfg.get("two_hop"):
        return two_hop(ask, cfg["chunker"], cfg["k"])
    if cfg.get("hybrid"):
        return hybrid_search(ask, cfg["chunker"], cfg["k"], idtok=cfg.get("idtok", False))
    where = infer_filter(question) if cfg.get("use_filter") else None
    return vector_search(ask, cfg["chunker"], cfg["k"], where)
