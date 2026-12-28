import hashlib
import uuid

import pytest
from fastapi.testclient import TestClient

from app.database import get_db
from app.main import app
from app.routers import documents as document_routes


class FakeScalars:
    def __init__(self, rows):
        self.rows = rows

    def first(self):
        return self.rows[0] if self.rows else None

    def all(self):
        return self.rows


class FakeDB:
    def __init__(self):
        self.documents = []

    def execute(self, *_args, **_kwargs):
        return None

    def scalars(self, statement):
        rows = list(self.documents)
        for condition in statement._where_criteria:
            column_name = condition.left.key
            expected_value = condition.right.value
            rows = [
                document
                for document in rows
                if getattr(document, column_name) == expected_value
            ]
        return FakeScalars(rows)

    def add(self, document):
        if document.id is None:
            document.id = uuid.uuid4()
        if document.chunk_count is None:
            document.chunk_count = 0
        self.documents.append(document)

    def refresh(self, _document):
        pass

    def commit(self):
        pass

    def delete(self, document):
        self.documents.remove(document)

    def get(self, _model, document_id):
        return next(
            (document for document in self.documents if document.id == document_id),
            None,
        )


@pytest.fixture
def api_fixture(tmp_path, monkeypatch):
    db = FakeDB()
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    monkeypatch.setattr(document_routes.settings, "upload_dir", str(tmp_path))

    process_calls = []
    monkeypatch.setattr(
        document_routes,
        "process_document",
        lambda document_id, path: process_calls.append((document_id, path)),
    )
    return TestClient(app), db, process_calls


def test_health_endpoint(api_fixture):
    client, _db, _process_calls = api_fixture

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "connected"}


def test_upload_deduplicates_by_sha256_and_replace_reindexes(api_fixture, tmp_path):
    client, db, process_calls = api_fixture
    contents = b"consistent content"
    expected_hash = hashlib.sha256(contents).hexdigest()

    first = client.post(
        "/documents/upload",
        files={"file": ("document.txt", contents, "text/plain")},
    )
    assert first.status_code == 202
    first_payload = first.json()
    assert first_payload["content_hash"] == expected_hash
    db.documents[0].status = "ready"
    original_path = next(tmp_path.glob(f"{first_payload['id']}_*"))

    duplicate = client.post(
        "/documents/upload",
        files={"file": ("document.txt", contents, "text/plain")},
    )
    assert duplicate.status_code == 202
    assert duplicate.json()["deduplicated"] is True
    assert duplicate.json()["content_hash"] == first_payload["content_hash"]
    assert len(db.documents) == 1
    assert len(process_calls) == 1

    replaced = client.post(
        "/documents/upload?replace=true",
        files={"file": ("document.txt", contents, "text/plain")},
    )
    assert replaced.status_code == 202
    assert replaced.json()["deduplicated"] is False
    assert replaced.json()["id"] != first_payload["id"]
    assert replaced.json()["content_hash"] == expected_hash
    assert not original_path.exists()
    assert len(db.documents) == 1
    assert len(process_calls) == 2

    changed_contents = contents[:-1] + bytes([contents[-1] ^ 1])
    changed = client.post(
        "/documents/upload",
        files={"file": ("changed.txt", changed_contents, "text/plain")},
    )
    assert changed.status_code == 202
    assert changed.json()["content_hash"] == hashlib.sha256(changed_contents).hexdigest()
    assert changed.json()["content_hash"] != expected_hash


def test_upload_rejects_unsupported_extension(api_fixture):
    client, _db, _process_calls = api_fixture

    response = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"dummy", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "Only PDF, DOCX, and TXT" in response.json()["detail"]


def test_delete_nonexistent_document_returns_404(api_fixture):
    client, _db, _process_calls = api_fixture

    response = client.delete(f"/documents/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "valid question", "mode": "invalid"},
    ],
)
def test_query_rejects_invalid_payloads(api_fixture, payload):
    client, _db, _process_calls = api_fixture

    response = client.post("/query", json=payload)

    assert response.status_code == 422


def test_cors_preflight_allows_production_frontend_origin(api_fixture):
    client, _db, _process_calls = api_fixture
    origin = "https://enterprise-doc-intel-rag.vercel.app"

    response = client.options(
        "/documents/upload",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
