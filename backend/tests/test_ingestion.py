import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services import ingestion


class FakeSession:
    def __init__(self, document):
        self.document = document
        self.closed = False

    def get(self, _model, document_id):
        return self.document if self.document.id == document_id else None

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        self.closed = True


def _process_document_with_fake_db(monkeypatch, file_path, file_type):
    document = SimpleNamespace(
        id=uuid.uuid4(),
        file_type=file_type,
        status="pending",
        error_message=None,
        chunk_count=0,
    )
    db = FakeSession(document)
    monkeypatch.setattr(ingestion, "SessionLocal", lambda: db)
    monkeypatch.setattr(
        ingestion,
        "embed_texts",
        lambda _texts: pytest.fail("empty or invalid documents must not be embedded"),
    )

    ingestion.process_document(document.id, file_path)
    return document, db


@pytest.mark.parametrize("contents", [b"", b" \n\t  "])
def test_empty_and_whitespace_txt_fail_cleanly(contents, tmp_path: Path, monkeypatch):
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(contents)

    assert ingestion.extract_and_chunk(file_path, "txt") == []

    document, db = _process_document_with_fake_db(monkeypatch, file_path, "txt")

    assert document.status == "failed"
    assert document.error_message == "No extractable text found in document."
    assert db.closed


def test_corrupt_pdf_is_marked_failed_without_escaping(tmp_path: Path, monkeypatch):
    file_path = tmp_path / "corrupt.pdf"
    file_path.write_bytes(b"not a valid PDF")

    document, db = _process_document_with_fake_db(monkeypatch, file_path, "pdf")

    assert document.status == "failed"
    assert document.error_message
    assert len(document.error_message) <= 1000
    assert db.closed


def test_chunking_respects_token_limit_and_overlap_for_long_paragraphs():
    text = "\n\n".join(
        f"Paragraph {index}: " + "The quick brown fox jumps over the lazy dog. " * 90
        for index in range(8)
    )
    source_tokens = ingestion._tokenizer.encode(text)
    chunks = ingestion._chunk_text(text)

    expected_starts = []
    start = 0
    while start < len(source_tokens):
        expected_starts.append(start)
        if start + 450 >= len(source_tokens):
            break
        start += 450 - 60

    assert len(chunks) == len(expected_starts)
    for chunk, start in zip(chunks, expected_starts):
        expected_content = ingestion._tokenizer.decode(source_tokens[start : start + 450]).strip()
        assert chunk["content"] == expected_content
        assert len(ingestion._tokenizer.encode(chunk["content"])) <= 450

    assert all(
        next_start - start == 390
        and start + 450 - next_start == 60
        for start, next_start in zip(expected_starts, expected_starts[1:])
    )
