import uuid

import pytest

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
    assert fused[0]["score"] == pytest.approx(2 / 62)
    assert fused[0]["score"] > fused[1]["score"]


def test_hybrid_rerank_limits_cross_encoder_candidates_and_keeps_top_k(monkeypatch):
    candidates = [
        {"id": uuid.uuid4(), "content": f"chunk {index}", "score": 30 - index}
        for index in range(30)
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


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank"])
def test_empty_candidates_return_empty_results_in_every_mode(monkeypatch, mode):
    _patch_retrieval_inputs(monkeypatch, [])
    monkeypatch.setattr(
        retrieval,
        "get_reranker",
        lambda: pytest.fail("empty candidates must not invoke the cross-encoder"),
    )

    results, _ = retrieval.retrieve_chunks(object(), "query", top_k=5, mode=mode)

    assert results == []


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank"])
def test_fewer_candidates_than_top_k_are_returned(monkeypatch, mode):
    candidates = [
        {"id": uuid.uuid4(), "content": f"chunk {index}", "score": index}
        for index in range(2)
    ]
    _patch_retrieval_inputs(monkeypatch, candidates)

    if mode == "dense":
        monkeypatch.setattr(retrieval, "_dense_search", lambda *_args, **_kwargs: candidates)
    elif mode == "hybrid_rerank":
        class Reranker:
            def predict(self, pairs):
                return [0.2, 0.8][: len(pairs)]

        monkeypatch.setattr(retrieval, "get_reranker", lambda: Reranker())
    else:
        monkeypatch.setattr(
            retrieval, "get_reranker", lambda: pytest.fail("hybrid mode must not rerank")
        )

    results, _ = retrieval.retrieve_chunks(object(), "query", top_k=5, mode=mode)

    assert len(results) == 2
    assert {item["id"] for item in results} == {item["id"] for item in candidates}


def test_document_id_filter_excludes_other_documents():
    selected_id = uuid.uuid4()
    other_id = uuid.uuid4()
    rows = [
        {"id": uuid.uuid4(), "document_id": selected_id, "content": "selected"},
        {"id": uuid.uuid4(), "document_id": other_id, "content": "other"},
    ]

    class FakeResult:
        def __init__(self, result_rows):
            self.result_rows = result_rows

        def mappings(self):
            return self

        def all(self):
            return self.result_rows

    class FilteringDB:
        def __init__(self):
            self.statements = []

        def execute(self, statement, params):
            statement_text = str(statement)
            self.statements.append((statement_text, params))
            assert "c.document_id = ANY(CAST(:doc_ids AS uuid[]))" in statement_text
            filtered_rows = [
                row for row in rows if str(row["document_id"]) in params["doc_ids"]
            ]
            return FakeResult(filtered_rows)

    db = FilteringDB()
    document_ids = [selected_id]

    dense = retrieval._dense_search(db, [0.1], document_ids=document_ids)
    sparse = retrieval._sparse_search(db, "query", document_ids=document_ids)

    assert [row["document_id"] for row in dense] == [selected_id]
    assert [row["document_id"] for row in sparse] == [selected_id]
    assert all(call[1]["doc_ids"] == [str(selected_id)] for call in db.statements)
