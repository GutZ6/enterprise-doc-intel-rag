# Enterprise Document Intelligence (RAG)

A full-stack Retrieval-Augmented Generation (RAG) system built for grounded question answering over PDF, DOCX, and TXT documents—featuring **hybrid search (`pgvector` HNSW + PostgreSQL `tsvector` RRF)**, **cross-encoder reranking**, **SSE streaming**, **inline citation verification**, and an **LLM-as-judge faithfulness checker**.

- **Live App:** [enterprise-doc-intel-rag.vercel.app](https://enterprise-doc-intel-rag.vercel.app)
- **API Docs (Swagger):** [enterprise-doc-intel-rag-production-f4f0e4af.up.railway.app/docs](https://enterprise-doc-intel-rag-production-f4f0e4af.up.railway.app/docs)
- **Repository:** [github.com/GutZ6/enterprise-doc-intel-rag](https://github.com/GutZ6/enterprise-doc-intel-rag)

---

## Key Features

- **Async Document Ingestion:** Upload PDF, DOCX, or TXT files via FastAPI `BackgroundTasks` with live status tracking (`pending`, `processing`, `ready`, `failed`).
- **Content Deduplication:** SHA-256 hashing prevents duplicate uploads while supporting explicit re-indexing via `?replace=true`.
- **Token-Aware Chunking:** Overlapping chunks (450 tokens, 60-token overlap) preserving page and section metadata.
- **Hybrid Search + Reranking:**
  - `dense`: Local 384-dim embeddings (`BAAI/bge-small-en-v1.5`) indexed with `pgvector` HNSW (`vector_cosine_ops`).
  - `hybrid`: Combines dense vector search and PostgreSQL full-text search (`tsvector` + GIN) using Reciprocal Rank Fusion (`k=60`). *(Default in the live UI for fast ~3s end-to-end responses.)*
  - `hybrid_rerank`: Fuses candidates with RRF and reranks them using `cross-encoder/ms-marco-MiniLM-L-6-v2` before returning the final `top_k`.
- **Grounded Generation & Verification:**
  - Real-time Server-Sent Events (SSE) streaming via `POST /query/stream`.
  - Inline `[1]`, `[2]` citations with regex verification and abstention when context is missing.
  - Secondary LLM-as-judge pass (`verify_faithfulness`) labeling answers as `grounded`, `partial`, or `unsupported` with a percentage score and flagged claims to verify.
- **Modern Next.js UI:** Drag-and-drop uploads, optimistic deletes with rollback, document checkbox filtering, clickable citations linked to collapsible source cards, markdown answer rendering, copy button, human-readable latency, and starter prompts.

---

## Architecture

```text
Next.js 16 (Vercel)
   │  REST + SSE Streaming
   ▼
FastAPI Backend (Railway, Docker)
   ├── Async Ingestion  ──► PyMuPDF (fitz) / python-docx / tiktoken
   ├── Embeddings       ──► BAAI/bge-small-en-v1.5 (384-dim, local CPU)
   ├── Hybrid Retrieval ──► Neon PostgreSQL 16 + pgvector (HNSW) + tsvector (GIN) + RRF (k=60)
   ├── Reranker         ──► cross-encoder/ms-marco-MiniLM-L-6-v2 (top-10 fused → top_k)
   └── LLM & Judge      ──► Groq API (openai/gpt-oss-120b)
```

---

## Retrieval Benchmark (25 Questions, 3 Papers)

Evaluated using `backend/eval/run_eval.py` across 25 questions generated from three public arXiv papers:
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/pdf/2005.11401)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/pdf/1810.04805)

| Mode | Recall@5 | Recall@10 | MRR | Avg Retrieval Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.720 | 0.840 | 0.627 | 28.2 ms | 29.5 ms |
| `hybrid` (RRF) | 0.720 | 0.840 | 0.666 | 37.7 ms | 53.0 ms |
| `hybrid_rerank` *(top-25 pool)* | **0.920** | **0.920** | **0.900** | 3463.2 ms | 3695.0 ms |

**Takeaways (at top-25 rerank pool):**
- `dense` → `hybrid`: **+0.039 MRR (+6.2% relative)** for only **+9.5 ms** avg latency.
- `dense` → `hybrid_rerank`: **+0.200 Recall@5 (+27.8% relative)** and **+0.273 MRR (+43.5% relative)**.

> **Production Latency Note:** End-to-end testing on Railway's shared CPU showed `dense` (~2.4s) and `hybrid` (~3.0s) vs. `hybrid_rerank` (~17–22s with a 25-candidate pool). In production, the UI defaults to **`hybrid` (RRF)** and the reranker pool was tuned from **25 → 10** fused candidates to keep CPU latency practical while preserving the option to toggle higher-precision reranking. The benchmark figures above reflect the `top-25` run; re-run `backend/eval/run_eval.py` to compare `top-10` directly.

---

## Engineering Decisions & Fixes

- **Preventing Railway OOM crashes:** Replaced `pymupdf4llm` (which pulled in heavy layout/ONNX dependencies alongside PyTorch) with lightweight PyMuPDF (`fitz`) for PDF extraction.
- **Latency vs. accuracy tuning:** Kept `hybrid` (RRF) as the default mode and trimmed cross-encoder candidates from 25 to 10 for shared-CPU deployment.
- **Optimistic UI deletes:** Removing a document updates the sidebar immediately with a spinner and rolls back if the backend call fails, hiding cold-start delays on serverless Postgres/container tiers.
- **Database schema versioning:** Managed with Alembic (`0001_add_content_hash`) alongside startup table creation.

---

## Tech Stack

- **Backend:** Python, FastAPI, SQLAlchemy 2.0, Alembic, PostgreSQL 16 + `pgvector`, Sentence Transformers, PyMuPDF (`fitz`), `python-docx`, `tiktoken`, OpenAI SDK (Groq endpoint)
- **Frontend:** Next.js 16 (App Router), React, TypeScript, Tailwind CSS, `lucide-react`
- **Testing & Infra:** `pytest`, Docker / Docker Compose, GitHub, Neon (Postgres), Railway (Backend), Vercel (Frontend)

---

## Local Setup

### 1. Clone the repository
```bash
git clone [https://github.com/GutZ6/enterprise-doc-intel-rag.git](https://github.com/GutZ6/enterprise-doc-intel-rag.git)
cd enterprise-doc-intel-rag
```

### 2. Start PostgreSQL (`pgvector`) with Docker
```bash
docker compose up -d db
```
*(Local Postgres is mapped to host port `5433` to avoid colliding with existing Postgres services on `5432`.)*

### 3. Configure and run the Backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env`:
```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/docintel
LLM_API_KEY=your_groq_api_key
LLM_BASE_URL=[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)
LLM_MODEL=openai/gpt-oss-120b
```

Run migrations and start FastAPI:
```bash
python -m alembic upgrade head
uvicorn app.main:app --reload
```

### 4. Configure and run the Frontend
```bash
cd ../frontend
npm install
```

Create `frontend/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Start Next.js:
```bash
npm run dev
```
Open `http://localhost:3000`.

---

## Running Tests & Evaluation

From `backend/` (with `.venv` activated):

```bash
# Unit & API tests (32 passing)
python -m pytest

# Retrieval benchmark
python eval/run_eval.py
```

---

## Deployment

- **Database:** Neon (PostgreSQL 16 with `CREATE EXTENSION IF NOT EXISTS vector;`)
- **Backend:** Railway (Root Directory `/backend`, Dockerfile builder)
- **Frontend:** Vercel (Root Directory `frontend`, Next.js preset, `NEXT_PUBLIC_API_URL` pointing to the Railway backend)

---

## Author

Built by **Abhay** ([@GutZ6](https://github.com/GutZ6)) — Backend / AI Engineering portfolio project.