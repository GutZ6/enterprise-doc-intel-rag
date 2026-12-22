import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import Document
from app.services.ingestion import process_document

router = APIRouter(prefix="/documents", tags=["documents"])
ALLOWED_TYPES = {".pdf": "pdf", ".docx": "docx", ".txt": "txt"}


class DocumentOut(BaseModel):
    id: uuid.UUID
    filename: str
    file_type: str
    content_hash: str | None = None
    status: str
    error_message: str | None
    chunk_count: int
    deduplicated: bool = False

    model_config = {"from_attributes": True}


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    replace: bool = Query(default=False, description="Re-index if same filename already exists"),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, and TXT files are supported.")

    data = await file.read()
    content_hash = hashlib.sha256(data).hexdigest()
    safe_name = Path(file.filename or f"document{ext}").name

    existing_same_hash = db.scalars(
        select(Document).where(Document.content_hash == content_hash, Document.status == "ready")
    ).first()
    if existing_same_hash and not replace:
        out = DocumentOut.model_validate(existing_same_hash)
        out.deduplicated = True
        return out

    if replace:
        old_docs = db.scalars(select(Document).where(Document.filename == safe_name)).all()
        for old in old_docs:
            for f in Path(settings.upload_dir).glob(f"{old.id}_*"):
                f.unlink(missing_ok=True)
            db.delete(old)
        db.commit()

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    doc_id = uuid.uuid4()
    saved_path = upload_dir / f"{doc_id}_{safe_name}"
    saved_path.write_bytes(data)

    doc = Document(
        id=doc_id,
        filename=safe_name,
        file_type=ALLOWED_TYPES[ext],
        content_hash=content_hash,
        status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(process_document, doc.id, saved_path)
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.created_at.desc())).all()


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.get(Document, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    for f in Path(settings.upload_dir).glob(f"{doc_id}_*"):
        f.unlink(missing_ok=True)
    db.delete(doc)
    db.commit()