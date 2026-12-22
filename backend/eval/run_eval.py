import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import SessionLocal
from app.services.embeddings import embed_query
from app.services.retrieval import get_reranker, retrieve_chunks


def is_relevant(chunk: dict, expected_substrings: list[str], expected_filename: str | None) -> bool:
    if expected_filename and chunk["filename"] != expected_filename:
        return False
    text = chunk["content"].lower()
    return any(sub.lower() in text for sub in expected_substrings)


def evaluate_mode(db, dataset: list[dict], mode: str) -> dict:
    r5_hits = 0
    r10_hits = 0
    rr_sum = 0.0
    latencies = []

    for row in dataset:
        chunks, latency_ms = retrieve_chunks(db, row["question"], top_k=10, mode=mode)
        latencies.append(latency_ms)

        first_rank = None
        for rank, chunk in enumerate(chunks, start=1):
            if is_relevant(chunk, row["expected_substrings"], row.get("expected_filename")):
                first_rank = rank
                break

        if first_rank is not None:
            r10_hits += 1
            if first_rank <= 5:
                r5_hits += 1
            rr_sum += 1.0 / first_rank

    n = len(dataset)
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[min(int(0.95 * n), n - 1)] if n else 0.0
    avg_lat = sum(latencies) / n if n else 0.0

    return {
        "mode": mode,
        "recall_at_5": round(r5_hits / n, 4),
        "recall_at_10": round(r10_hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "avg_ms": round(avg_lat, 1),
        "p95_ms": round(p95, 1),
    }


def main():
    embed_query("warmup")
    get_reranker()

    dataset = json.loads(Path("eval/dataset.json").read_text(encoding="utf-8-sig"))
    db = SessionLocal()
    try:
        results = [evaluate_mode(db, dataset, m) for m in ("dense", "hybrid", "hybrid_rerank")]
    finally:
        db.close()

    print("\n| Mode | Recall@5 | Recall@10 | MRR | Avg (ms) | p95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['mode']} | {r['recall_at_5']:.3f} | {r['recall_at_10']:.3f} | "
            f"{r['mrr']:.3f} | {r['avg_ms']} | {r['p95_ms']} |"
        )

    Path("eval/results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
