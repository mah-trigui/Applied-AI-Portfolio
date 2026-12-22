# Portfolio: applied AI project module
import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from shared.embeddings import embed
from shared.llm_client import chat
from p1_rag_assistant.src.index import get_client

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"


@lru_cache(maxsize=None)
def _col(chunker):
    return get_client().get_collection(f"chunks_{chunker}")


def _tokens(text, idtok):
    base = re.findall(r"\w+", text.lower())
    if not idtok:
        return base
    return base + re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", text.lower())  # keep ids like cmp-05 whole


@lru_cache(maxsize=None)
def _bm25(chunker, idtok=False):
    data = _col(chunker).get(include=["documents", "metadatas"])
    return BM25Okapi([_tokens(d, idtok) for d in data["documents"]]), data


def infer_filter(q: str):
    """Simple rule-based router for document type (used by variant v4)."""
    query = q.lower()
    is_month = re.search(rf"\b({MONTHS})\b\s+\d{{4}}", query) is not None
    is_camp = "campaign" in query or "cmp-" in query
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
    r = _col(chunker).query(query_embeddings=embed([q]), n_results=k, where=where)
    return [dict(chunk_id=i, text=d, score=round(1 - dist, 4), **m)
            for i, d, dist, m in zip(r["ids"][0], r["documents"][0], r["distances"][0], r["metadatas"][0])]


def hybrid_search(q, chunker, k, pool=20, rrf_k=60, idtok=False):
    bm25, data = _bm25(chunker, idtok)
    scores = bm25.get_scores(_tokens(q, idtok))
    bm_rank = sorted(range(len(scores)), key=lambda i: -scores[i])[:pool]
    bm_ids = [data["ids"][i] for i in bm_rank]
    vec = vector_search(q, chunker, pool)
    fused = {}
    for rank, cid in enumerate(bm_ids):
        fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank)
    for rank, c in enumerate(vec):
        fused[c["chunk_id"]] = fused.get(c["chunk_id"], 0) + 1 / (rrf_k + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    by_id = {data["ids"][i]: i for i in range(len(data["ids"]))}
    return [dict(chunk_id=c, text=data["documents"][by_id[c]], score=round(fused[c], 4), **data["metadatas"][by_id[c]])
            for c in top]


def two_hop(question, chunker, k, idtok=True):
    """Multi-hop retrieval for 'the month campaign CMP-XX started' style questions.

    Hop 1: normal hybrid search (finds the campaign doc via its id token).
    Hop 2: read the campaign doc's start date, derive the monthly-report id
    (RPT-YYYY-MM) for that month and fetch its chunks with a metadata filter.
    """
    hops = hybrid_search(question, chunker, k, idtok=idtok)
    m = re.search(r"cmp-\d+", question.lower())
    if not m:
        return hops
    camp_id = m.group(0).upper()
    camp = next((c for c in hops if c["doc_id"] == camp_id), None)
    if camp is None:  # campaign not in top-k: try a targeted fetch
        got = _col(chunker).get(where={"doc_id": camp_id}, include=["metadatas"])
        if not got["ids"]:
            return hops
        date = got["metadatas"][0]["date"]
    else:
        date = camp["date"]
    rpt_id = "RPT-" + date[:7].replace("-", "-")  # 2024-06-01 -> RPT-2024-06
    extra = _col(chunker).get(where={"doc_id": rpt_id}, include=["documents", "metadatas"])
    joined = [dict(chunk_id=i, text=d, score=99.0, **mt)
              for i, d, mt in zip(extra["ids"], extra["documents"], extra["metadatas"])]
    # keep only the section of the report matching the segment named in the question
    seg = next((s for s in ("SME", "Large Enterprise", "Public Sector", "Wholesale Carrier")
                if s.lower() in question.lower()), None)
    if seg:
        kept = [c for c in joined if f"## {seg}" in c["text"]]
        joined = kept or joined
    # keep the campaign chunks + the joined report, capped at k+2
    seen, out = set(), []
    for c in hops + joined:
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            out.append(c)
    return out[: k + 2]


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
}


def search(question: str, variant: str):
    cfg = VARIANTS[variant]
    q = rewrite_query(question) if cfg.get("rewrite") else question
    if cfg.get("two_hop"):
        return two_hop(q, cfg["chunker"], cfg["k"])
    if cfg.get("hybrid"):
        return hybrid_search(q, cfg["chunker"], cfg["k"], idtok=cfg.get("idtok", False))
    where = infer_filter(question) if cfg.get("use_filter") else None
    return vector_search(q, cfg["chunker"], cfg["k"], where)
