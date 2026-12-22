# Enterprise Document Intelligence (RAG)

**Live Demo:** [enterprise-doc-intel-rag.vercel.app](https://enterprise-doc-intel-rag.vercel.app) · **API Docs:** [Swagger UI](https://enterprise-doc-intel-rag-production-f4f0e4af.up.railway.app/docs)

A full-stack Retrieval-Augmented Generation (RAG) system for ingesting PDF, DOCX, and TXT documents and answering questions with **verifiable inline citations**, **hybrid search + cross-encoder reranking**, **SSE token streaming**, **LLM-as-judge faithfulness verification**, and **quantitative retrieval evaluation (`Recall@K`, `MRR`)**.

## Architecture

```
PDF / DOCX / TXT
   │
   ▼
FastAPI BackgroundTasks ──► PyMuPDF / python-docx ──► Token Chunker (450 tok, 60 overlap)
   │                                                          │
   ▼                                                          ▼
SHA-256 Deduplication                                BAAI/bge-small-en-v1.5 (384-dim)
   │                                                          │
   └──────────────────► PostgreSQL + pgvector ◄───────────────┘
                         ├── HNSW index (cosine similarity)
                         └── GIN index (generated tsvector)
                                        │
                     ┌──────────────────┴──────────────────┐
                     ▼                                     ▼
             Dense Top-25 (pgvector)             Sparse Top-25 (ts_rank_cd)
                     └──────────────► RRF (k=60) ◄─────────┘
                                          │
                                          ▼
                          Cross-Encoder Reranker (MiniLM-L-6-v2)
                                          │
                                          ▼
                        Top-K Chunks ──► Groq LLM (SSE Stream)
                                          │
                                          ▼
                     Inline [1] Citations + Faithfulness Judge
```

## Key Features

- **Async Ingestion & Deduplication:** Parses PDFs (PyMuPDF), DOCX (`python-docx`), and TXT via FastAPI `BackgroundTasks` with status polling (`pending` → `processing` → `ready` / `failed`). Uses **SHA-256 content hashes** to skip duplicate uploads and supports `?replace=true` re-indexing.
- **Hybrid Retrieval + Reranking:** Combines `pgvector` HNSW cosine similarity and Postgres full-text search (`websearch_to_tsquery` + `ts_rank_cd`) via **Reciprocal Rank Fusion (k = 60)**, then re-scores the top 25 candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Streaming Grounded Answers:** Streams tokens word-by-word over **Server-Sent Events (`POST /query/stream`)**, enforces inline `[1]`, `[2]` citations or abstention when context is missing, and validates citation indices against retrieved chunks.
- **Faithfulness Verification:** Runs an LLM-as-judge post-check returning `grounded` / `partial` / `unsupported`, a normalized score, and any flagged unsupported claims.
- **Database Migrations & Tests:** Versioned schema management with **Alembic** and automated unit/API tests with **`pytest`**.
- **Interactive Next.js UI:** Multi-turn Q&A workspace with document filtering, duplicate-upload notices, live retrieval-mode toggle (`Dense Only` / `Hybrid (RRF)` / `Hybrid + Rerank`), faithfulness badges, and clickable citations that scroll to and highlight the exact source chunk and page.

## Retrieval Evaluation

Benchmarked across **25 factual questions** generated over 3 public ML papers (*Attention Is All You Need*, *RAG*, and *BERT* — 15–19 pages each) using `backend/eval/generate_dataset.py` and `backend/eval/run_eval.py`:

| Mode | Recall@5 | Recall@10 | MRR | Avg (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.720 | 0.840 | 0.627 | 28.2 | 29.5 |
| `hybrid` | 0.720 | 0.840 | 0.666 | 37.7 | 53.0 |
| `hybrid_rerank` | **0.920** | **0.920** | **0.900** | 3463.2 | 3695.0 |

**Key findings:**
- Adding **RRF hybrid search** improved MRR by **+6.2%** (`0.627 → 0.666`) with only **~9.5 ms** extra CPU latency.
- Adding **cross-encoder reranking** boosted **Recall@5 by +27.8%** (`0.720 → 0.920`) and **MRR by +43.5%** (`0.627 → 0.900`), trading ~3.5 s CPU compute for precision-critical QA.

## Tech Stack

- **Backend:** Python, FastAPI, SQLAlchemy 2.0, Alembic, PostgreSQL + `pgvector`, Sentence Transformers, PyMuPDF, OpenAI SDK
- **Frontend:** Next.js (App Router), TypeScript, Tailwind CSS
- **Deployment:** Vercel (Frontend), Railway (Docker Backend), Neon (PostgreSQL + `pgvector`), Groq (LLM API)
- **Testing & Tooling:** `pytest`, Docker & Docker Compose

## Quickstart (Local)

### 1. Start PostgreSQL + `pgvector`
```bash
docker compose up -d db
```

### 2. Run the Backend
```bash
cd backend
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
```
Create `backend/.env`:
```env
DATABASE_URL=postgresql+psycopg://postgres:postgrespassword@127.0.0.1:5433/doc_intel
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)
LLM_MODEL=openai/gpt-oss-120b
```
Apply migrations and start FastAPI:
```bash
python -m alembic upgrade head
uvicorn app.main:app --reload
```

### 3. Run the Frontend
```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)" > .env.local
npm run dev
```
Open `http://localhost:3000`.

## Tests & Evaluation
```bash
cd backend
python -m pytest -v
python eval/generate_dataset.py
python eval/run_eval.py
```
