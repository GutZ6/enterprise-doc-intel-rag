from pathlib import Path
from app.services.ingestion import _chunk_text, extract_and_chunk


def test_chunk_text_empty_returns_empty():
    assert _chunk_text("   \n\t ") == []


def test_chunk_text_respects_overlap_and_metadata():
    text = "# Architecture\n\n" + ("word " * 600)
    chunks = _chunk_text(text, page_number=3, max_tokens=200, overlap=50)
    assert len(chunks) >= 3
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["section_title"] == "Architecture"


def test_extract_txt_file(tmp_path: Path):
    sample = tmp_path / "notes.txt"
    sample.write_text("# Intro\nEnterprise RAG uses hybrid retrieval.", encoding="utf-8")
    chunks = extract_and_chunk(sample, "txt")
    assert len(chunks) == 1
    assert "hybrid retrieval" in chunks[0]["content"]
