import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models import Chunk, Document

client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def main(target_count: int = 25):
    db = SessionLocal()
    try:
        rows = db.execute(
            select(Chunk.content, Document.filename)
            .join(Document, Document.id == Chunk.document_id)
            .where(Document.status == "ready")
        ).all()
    finally:
        db.close()

    candidates = [r for r in rows if len(r.content.strip()) > 200]
    if not candidates:
        raise SystemExit("No ready chunks found. Upload 2-3 PDFs first.")

    sampled = random.sample(candidates, min(target_count, len(candidates)))
    dataset = []

    for idx, (content, filename) in enumerate(sampled, start=1):
        prompt = (
            "Given this document excerpt, write 1 specific factual question that can ONLY be "
            "answered from this excerpt, and pick 2 exact short phrases (2-4 words each) copied "
            "verbatim from the excerpt that must appear in a matching chunk.\n"
            'Return ONLY valid JSON: {"question": "...", "expected_substrings": ["...", "..."]}\n\n'
            f"Excerpt:\n{content[:1500]}"
        )
        try:
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw = (resp.choices[0].message.content or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
            item = json.loads(raw)
            if item.get("question") and item.get("expected_substrings"):
                item["expected_filename"] = filename
                dataset.append(item)
                print(f"[{idx}/{len(sampled)}] Generated question for {filename}")
        except Exception as e:
            print(f"[{idx}/{len(sampled)}] Skipped ({e})")

    Path("eval/dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"\nSaved {len(dataset)} eval questions to eval/dataset.json")


if __name__ == "__main__":
    main()
