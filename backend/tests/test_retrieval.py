import uuid

from app.services import retrieval
from app.services.retrieval import reciprocal_rank_fusion


def _patch_retrieval_inputs(monkeypatch, candidates):
    monkeypatch.setattr(retrieval, "embed_query", lambda _query: [])
    monkeypatch.setattr(retrieval, "_dense_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retrieval, "_sparse_search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(retrieval, "reciprocal_rank_fusion", lambda *_args, **_kwargs: candidates)


def test_rrf_boosts_chunks_in_both_lists():
    shared_id = uuid.uuid4()
    dense_only_id = uuid.uuid4()
    sparse_only_id = uuid.uuid4()

    dense = [
        {"id": dense_only_id, "content": "dense only"},
        {"id": shared_id, "content": "in both"},
    ]
    sparse = [
        {"id": sparse_only_id, "content": "sparse only"},
        {"id": shared_id, "content": "in both"},
    ]

    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    assert fused[0]["id"] == shared_id
    # Rank 2 in dense (1/62) + Rank 2 in sparse (1/62) > Rank 1 in single list (1/61)
    assert fused[0]["score"] > fused[1]["score"]


def test_hybrid_rerank_limits_cross_encoder_candidates_and_keeps_top_k(monkeypatch):
    candidates = [
        {"id": uuid.uuid4(), "content": f"chunk {index}", "score": 25 - index}
        for index in range(25)
    ]
    _patch_retrieval_inputs(monkeypatch, candidates)

    class Reranker:
        pairs = []

        def predict(self, pairs):
            self.pairs = pairs
            return list(range(len(pairs)))

    reranker = Reranker()
    monkeypatch.setattr(retrieval, "get_reranker", lambda: reranker)

    results, _ = retrieval.retrieve_chunks(object(), "query", top_k=3, mode="hybrid_rerank")

    assert len(reranker.pairs) == 10
    assert [item["id"] for item in results] == [
        candidates[index]["id"] for index in (9, 8, 7)
    ]


def test_hybrid_mode_keeps_fused_top_k_without_reranking(monkeypatch):
    candidates = [
        {"id": uuid.uuid4(), "content": f"chunk {index}", "score": 25 - index}
        for index in range(25)
    ]
    _patch_retrieval_inputs(monkeypatch, candidates)
    monkeypatch.setattr(retrieval, "get_reranker", lambda: None)

    results, _ = retrieval.retrieve_chunks(object(), "query", top_k=3, mode="hybrid")

    assert [item["id"] for item in results] == [
        item["id"] for item in candidates[:3]
    ]
