import time
import uuid
from functools import lru_cache

from sentence_transformers import CrossEncoder
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.services.embeddings import embed_query


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model)


def _dense_search(
    db: Session, query_vec: list[float], limit: int = 25, document_ids: list[uuid.UUID] | None = None
) -> list[dict]:
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
    doc_filter = "AND c.document_id = ANY(CAST(:doc_ids AS uuid[]))" if document_ids else ""
    sql = text(f"""
        SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_number,
               c.section_title, c.content,
               1 - (c.embedding <=> CAST(:q_vec AS vector)) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'ready' {doc_filter}
        ORDER BY c.embedding <=> CAST(:q_vec AS vector)
        LIMIT :limit
    """)
    params = {"q_vec": vec_literal, "limit": limit}
    if document_ids:
        params["doc_ids"] = [str(x) for x in document_ids]
    rows = db.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def _sparse_search(
    db: Session, query: str, limit: int = 25, document_ids: list[uuid.UUID] | None = None
) -> list[dict]:
    doc_filter = "AND c.document_id = ANY(CAST(:doc_ids AS uuid[]))" if document_ids else ""
    sql = text(f"""
        SELECT c.id, c.document_id, d.filename, c.chunk_index, c.page_number,
               c.section_title, c.content,
               ts_rank_cd(c.search_vector, websearch_to_tsquery('english', :q)) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'ready'
          AND c.search_vector @@ websearch_to_tsquery('english', :q)
          {doc_filter}
        ORDER BY score DESC
        LIMIT :limit
    """)
    params = {"q": query, "limit": limit}
    if document_ids:
        params["doc_ids"] = [str(x) for x in document_ids]
    rows = db.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def reciprocal_rank_fusion(
    dense_results: list[dict], sparse_results: list[dict], k: int = 60
) -> list[dict]:
    scores: dict[uuid.UUID, float] = {}
    chunks_by_id: dict[uuid.UUID, dict] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["id"]
        chunks_by_id[cid] = item
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, item in enumerate(sparse_results, start=1):
        cid = item["id"]
        chunks_by_id.setdefault(cid, item)
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    fused = []
    for cid, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = dict(chunks_by_id[cid])
        entry["score"] = float(rrf_score)
        fused.append(entry)
    return fused


def retrieve_chunks(
    db: Session,
    query: str,
    top_k: int = 5,
    mode: str = "hybrid_rerank",
    document_ids: list[uuid.UUID] | None = None,
) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    q_vec = embed_query(query)

    if mode == "dense":
        results = _dense_search(db, q_vec, limit=top_k, document_ids=document_ids)
        return results, (time.perf_counter() - t0) * 1000

    dense_hits = _dense_search(db, q_vec, limit=25, document_ids=document_ids)
    sparse_hits = _sparse_search(db, query, limit=25, document_ids=document_ids)
    fused = reciprocal_rank_fusion(dense_hits, sparse_hits)[:25]

    if mode == "hybrid" or not fused:
        return fused[:top_k], (time.perf_counter() - t0) * 1000

    reranker = get_reranker()
    rerank_candidates = fused[:10]
    pairs = [(query, c["content"]) for c in rerank_candidates]
    rerank_scores = reranker.predict(pairs)
    for item, r_score in zip(rerank_candidates, rerank_scores):
        item["score"] = float(r_score)

    reranked = sorted(rerank_candidates, key=lambda x: x["score"], reverse=True)[:top_k]
    return reranked, (time.perf_counter() - t0) * 1000
