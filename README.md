# MemoryMesh: Conflict-Aware Long-Term AI Memory

MemoryMesh is a conflict-aware, temporally grounded long-term memory system for AI agents. Instead of blindly appending memories (`Store -> Retrieve -> Generate`), MemoryMesh tracks **temporal validity**, **source provenance**, **confidence**, **contradictions**, **context**, and **dependency relationships**, deciding whether new information should **Replace**, **Modify**, **Coexist with**, or **Reject** existing memories.

## Tech Stack
- **Language:** Python 3.11+
- **Backend:** FastAPI + Uvicorn
- **Agent Orchestration:** LangGraph
- **LLM & Embeddings:** Google Gemini (`langchain-google-genai`) or OpenAI (`langchain-openai`)
- **Vector Retrieval:** Chroma (`chromadb`)
- **Structured Memory & Graph:** PostgreSQL 16 (SQLAlchemy 2.0)

## Core API Endpoints
- `GET /health` — Check database and LLM provider configuration
- `POST /memories/ingest` — Extract atomic claims, resolve conflicts (`REPLACE` / `MODIFY` / `COEXIST` / `REJECT`), propagate dependency flags, and log provenance
- `GET /memories` — Query memories with optional `status`, `subject`, and `as_of` temporal filters
- `GET /memories/graph` — Inspect memory nodes and typed edges (`SUPERSEDES`, `CONTRADICTS`, `MODIFIES`, `DEPENDS_ON`, `CORROBORATES`) with optional `as_of` time-travel
- `GET /memories/{memory_id}` — Full memory details with edges and provenance
- `GET /memories/{memory_id}/provenance` — Chronological provenance audit trail
- `POST /memories/{memory_id}/resolve-dependency` — Resolve a flagged `needs_review` dependent memory

## Local Setup (Windows / PowerShell)

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Configure `.env`:
   - Set `GEMINI_API_KEY` (from Google AI Studio).
   - Create a `memorymesh` database in PostgreSQL 16 and update `DATABASE_URL`:
     ```sql
     CREATE DATABASE memorymesh;
     ```
3. Run the API server:
   ```powershell
   uvicorn app.main:app --reload
   ```
4. Run tests:
   ```powershell
   pytest -v
   ```
