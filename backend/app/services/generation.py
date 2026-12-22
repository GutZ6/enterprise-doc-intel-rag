import json
import re
from collections.abc import Generator

from openai import OpenAI
from app.config import settings

_client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

SYSTEM_PROMPT = """You are an enterprise document intelligence assistant.
Answer the user's question using ONLY the provided numbered context chunks.
Rules:
1. Cite every factual claim inline using the chunk number in square brackets, like [1] or [2].
2. Do NOT use outside knowledge or invent facts not present in the chunks.
3. If the chunks do not contain enough information to answer the question, reply:
   "I cannot find enough information in the provided documents to answer this question."
"""

ABSTAIN_TEXT = "I cannot find enough information in the provided documents to answer this question."


def _build_context_blocks(chunks: list[dict]) -> str:
    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        loc = f"Page {c['page_number']}" if c.get("page_number") else "Section"
        if c.get("section_title"):
            loc += f" - {c['section_title']}"
        context_blocks.append(f"[{idx}] ({c['filename']}, {loc}):\n{c['content']}")
    return "\n\n---\n\n".join(context_blocks)


def extract_used_citations(answer: str, num_chunks: int) -> list[int]:
    valid_nums = set(range(1, num_chunks + 1))
    return sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer) if int(m) in valid_nums})


def generate_grounded_answer(question: str, chunks: list[dict]) -> tuple[str, list[int]]:
    if not chunks:
        return ABSTAIN_TEXT, []

    user_msg = f"Context:\n\n{_build_context_blocks(chunks)}\n\nQuestion: {question}"
    resp = _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
    )
    answer = (resp.choices[0].message.content or "").strip()
    return answer, extract_used_citations(answer, len(chunks))


def stream_grounded_answer(question: str, chunks: list[dict]) -> Generator[str, None, None]:
    if not chunks:
        yield ABSTAIN_TEXT
        return

    user_msg = f"Context:\n\n{_build_context_blocks(chunks)}\n\nQuestion: {question}"
    stream = _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
        stream=True,
    )
    for event in stream:
        if event.choices and event.choices[0].delta and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def verify_faithfulness(question: str, answer: str, chunks: list[dict]) -> dict:
    if not chunks or ABSTAIN_TEXT.lower() in answer.lower():
        return {"grounded_score": 1.0, "verdict": "grounded", "unsupported_claims": []}

    judge_prompt = (
        "You are a strict RAG faithfulness evaluator.\n"
        "Compare the ANSWER against the CONTEXT chunks. Identify any factual claim in the "
        "ANSWER that is NOT directly supported by the CONTEXT.\n"
        'Return ONLY valid JSON: {"grounded_score": 0.0 to 1.0, "verdict": "grounded" | "partial" | "unsupported", "unsupported_claims": ["..."]}\n\n'
        f"CONTEXT:\n{_build_context_blocks(chunks)}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}"
    )
    try:
        resp = _client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
        data = json.loads(raw)
        score = max(0.0, min(1.0, float(data.get("grounded_score", 0.0))))
        verdict = data.get("verdict", "partial")
        if verdict not in ("grounded", "partial", "unsupported"):
            verdict = "grounded" if score >= 0.85 else "partial" if score >= 0.5 else "unsupported"
        claims = data.get("unsupported_claims") or []
        return {
            "grounded_score": round(score, 2),
            "verdict": verdict,
            "unsupported_claims": [str(c) for c in claims[:5]],
        }
    except Exception:
        return {"grounded_score": None, "verdict": "unverified", "unsupported_claims": []}
