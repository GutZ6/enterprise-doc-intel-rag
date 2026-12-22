import re
import uuid
from pathlib import Path

import docx
import pymupdf4llm
import tiktoken

from app.database import SessionLocal
from app.models import Chunk, Document
from app.services.embeddings import embed_texts

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _extract_heading(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return re.sub(r"^#+\s*", "", stripped)[:250]
    return None


def _chunk_text(
    text: str, page_number: int | None = None, section_title: str | None = None,
    max_tokens: int = 450, overlap: int = 60,
) -> list[dict]:
    tokens = _tokenizer.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    step = max(max_tokens - overlap, 1)
    while start < len(tokens):
        end = start + max_tokens
        chunk_str = _tokenizer.decode(tokens[start:end]).strip()
        if chunk_str:
            chunks.append({
                "content": chunk_str,
                "page_number": page_number,
                "section_title": _extract_heading(chunk_str) or section_title,
            })
        if end >= len(tokens):
            break
        start += step
    return chunks


def extract_and_chunk(file_path: Path, file_type: str) -> list[dict]:
    all_chunks: list[dict] = []

    if file_type == "pdf":
        pages = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
        last_section = None
        for idx, page in enumerate(pages):
            text = (page.get("text") or "").strip()
            if not text:
                continue
            page_num = page.get("metadata", {}).get("page") or (idx + 1)
            page_chunks = _chunk_text(text, page_number=int(page_num), section_title=last_section)
            if page_chunks and page_chunks[-1]["section_title"]:
                last_section = page_chunks[-1]["section_title"]
            all_chunks.extend(page_chunks)

    elif file_type == "docx":
        doc = docx.Document(str(file_path))
        current_section = None
        buffer: list[str] = []

        def flush_buffer():
            if buffer:
                all_chunks.extend(_chunk_text("\n".join(buffer), section_title=current_section))
                buffer.clear()

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style and para.style.name.startswith("Heading"):
                flush_buffer()
                current_section = text[:250]
            buffer.append(text)

        for table in doc.tables:
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            if rows:
                buffer.append("\n".join(rows))
        flush_buffer()

    elif file_type == "txt":
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        all_chunks.extend(_chunk_text(text))

    return all_chunks


def process_document(document_id: uuid.UUID, file_path: Path) -> None:
    db = SessionLocal()
    try:
        doc = db.get(Document, document_id)
        if not doc:
            return
        doc.status = "processing"
        db.commit()

        raw_chunks = extract_and_chunk(file_path, doc.file_type)
        if not raw_chunks:
            raise ValueError("No extractable text found in document.")

        vectors = embed_texts([c["content"] for c in raw_chunks])

        chunk_rows = [
            Chunk(
                document_id=doc.id,
                chunk_index=idx,
                page_number=c["page_number"],
                section_title=c["section_title"],
                content=c["content"],
                embedding=vec,
            )
            for idx, (c, vec) in enumerate(zip(raw_chunks, vectors))
        ]
        db.add_all(chunk_rows)
        doc.chunk_count = len(chunk_rows)
        doc.status = "ready"
        db.commit()
    except Exception as exc:
        db.rollback()
        doc = db.get(Document, document_id)
        if doc:
            doc.status = "failed"
            doc.error_message = str(exc)[:1000]
            db.commit()
    finally:
        db.close()
