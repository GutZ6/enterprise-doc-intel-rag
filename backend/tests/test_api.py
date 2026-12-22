from fastapi.testclient import TestClient
from app.database import get_db
from app.main import app


class FakeDB:
    def execute(self, *args, **kwargs):
        return None


def override_get_db():
    yield FakeDB()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "connected"}


def test_upload_rejects_unsupported_extension():
    resp = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"dummy", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Only PDF, DOCX, and TXT" in resp.json()["detail"]
