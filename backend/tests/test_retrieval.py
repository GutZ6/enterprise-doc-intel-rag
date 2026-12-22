import uuid
from app.services.retrieval import reciprocal_rank_fusion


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
