# MemoryMesh

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://memorymesh-tv3z.onrender.com)
[![API Docs](https://img.shields.io/badge/API%20Docs-Swagger%20UI-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://memorymesh-tv3z.onrender.com/docs)
[![Health](https://img.shields.io/badge/Status-Health%20Check-0A9EDC?style=for-the-badge)](https://memorymesh-tv3z.onrender.com/health)

> **Try MemoryMesh Live:** [**Launch the Interactive Memory Workbench →**](https://memorymesh-tv3z.onrender.com) · [**Explore API Docs →**](https://memorymesh-tv3z.onrender.com/docs)

Conflict-aware, temporally grounded long-term memory system for AI agents.

<details>
<summary><strong>Quick Interactive Tour (30 seconds on the Live App)</strong></summary>

1. Open [**memorymesh-tv3z.onrender.com**](https://memorymesh-tv3z.onrender.com) *(cold start on Render free tier may take ~30–50s on first visit)*.
2. Pick a scenario (`Payment Gateway Ops`, `Company Policy Updates`, or `Personal Assistant`) and click **`Load Sample`** (or click **`Run via LLM`** / add your own key via the BYOK key button).
3. Scrub the bottom **`Timeline`** slider or click **`Needs Review`** / **`Disputed / Rejected`** status pills to inspect temporal state transitions and lineage.
4. Open **`Compare Query`** and click **`Run Comparison`** to see **MemoryMesh** vs. **Standard Vector Retrieval** side by side, or test the **`Eval`** tab benchmark.

</details>

Conventional agent memory pipelines operate as append-only `Store -> Retrieve -> Generate` loops. Over time, stored facts become outdated, contradictory, duplicated, context-dependent, or unreliable. **MemoryMesh** models memory as a structured temporal graph backed by relational storage and semantic vector indexing, explicitly deciding whether incoming claims should **replace**, **modify**, **coexist with**, or **reject** existing knowledge.

---

## Architecture

```text
  Raw Input + Source + Context + Timestamp
                     |
                     v
       [ LangGraph Ingestion Pipeline ]
         1. Extract atomic claims (LLM structured output)
         2. Retrieve candidates (Chroma + PostgreSQL subject lookup)
         3. Classify conflict (REPLACE | MODIFY | COEXIST | REJECT)
         4. Commit state transitions, edges, and provenance logs
         5. Propagate dependency flags across DEPENDS_ON edges
                     |
         +-----------+-----------+
         |                       |
         v                       v
   PostgreSQL 16               Chroma
 (Memories, Edges,       (Vector Embeddings +
  Provenance Logs)        Metadata Filtering)
         |                       |
         +-----------+-----------+
                     |
                     v
       [ LangGraph Retrieval Pipeline ]
         1. Infer/apply context scope & as_of timestamp
         2. Rank by similarity, context match, confidence, & status
         3. Expand 1-hop graph relationships & conflict alerts
         4. Synthesize grounded response
```

### Memory Lifecycle & Graph Semantics

| Status | Meaning |
| :--- | :--- |
| `active` | Currently valid truth within its context scope |
| `historical` | Superseded or modified prior state (`valid_to` recorded) |
| `needs_review` | Flagged automatically because an upstream `DEPENDS_ON` memory changed |
| `disputed` | Conflicting claim from a comparable-reliability source retained for visibility |
| `rejected` | Duplicate corroboration or low-reliability contradiction excluded from active retrieval |

| Edge Type | Relationship |
| :--- | :--- |
| `SUPERSEDES` | New memory replaces an older memory (`REPLACE`) |
| `MODIFIES` | New memory refines or qualifies an earlier version (`MODIFY`) |
| `CONTRADICTS` | Direct semantic conflict in overlapping context |
| `DEPENDS_ON` | Downstream memory relies on an upstream entity/claim |
| `CORROBORATES` | Duplicate confirmation reinforcing an existing memory's confidence |

---

## Tech Stack

- **API & UI:** FastAPI, Uvicorn, Cytoscape.js workbench (`GET /`)
- **Orchestration:** LangGraph (`StateGraph` pipelines for ingestion and retrieval)
- **LLM & Embeddings:** Google Gemini (`langchain-google-genai`) or OpenAI (`langchain-openai`)
- **Vector Store:** Chroma (`chromadb`) with metadata filtering
- **Relational & Graph Store:** PostgreSQL 16 with SQLAlchemy 2.0
- **Evaluation & Testing:** `pytest`, custom multi-episode benchmark (`eval/run_eval.py`)
- **Packaging:** Docker & Docker Compose

---

## Project Structure

```text
memorymesh/
├── app/
│   ├── api/routes.py               # REST endpoints & dashboard route
│   ├── db/
│   │   ├── models.py               # Memory, MemoryEdge, ProvenanceLog ORM models
│   │   └── session.py              # Engine, session lifecycle, schema init
│   ├── schemas/memory.py           # Pydantic v2 request/response schemas
│   ├── services/
│   │   ├── conflict_graph.py       # LangGraph ingestion & conflict resolution
│   │   ├── retrieval_graph.py      # LangGraph context-aware retrieval & Naive RAG diff
│   │   ├── graph_service.py        # Temporal as_of filtering, graph & provenance queries
│   │   ├── ingestion.py            # Ingestion service entrypoint
│   │   ├── llm.py                  # Provider-agnostic Gemini/OpenAI integration
│   │   └── vector_store.py         # Persistent Chroma wrapper
│   ├── static/index.html           # Memory Graph & Conflict Workbench UI
│   ├── config.py                   # Environment configuration
│   └── main.py                     # FastAPI application factory
├── demo/
│   ├── conflict_scenario.py        # Intentional conflict & dependency scenario
│   └── run_conflict_demo.py        # CLI walkthrough runner
├── eval/
│   ├── dataset.json                # Multi-episode conflict & temporal benchmark
│   └── run_eval.py                 # Accuracy & p50/p95 latency evaluator
├── tests/
│   ├── test_ingestion.py
│   ├── test_conflict_engine.py
│   └── test_retrieval_and_demo.py
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Getting Started

### Prerequisites
- Python 3.11+
- PostgreSQL 16 (or Docker / SQLite for local prototyping)
- Google Gemini API key (or OpenAI API key)

### Local Setup

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_key_here
   GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
   GEMINI_EMBED_MODEL=models/gemini-embedding-001
   DATABASE_URL=postgresql+psycopg://postgres:your_password@localhost:5432/memorymesh
   ```

3. **Create the PostgreSQL database:**
   ```sql
   CREATE DATABASE memorymesh;
   ```

4. **Start the server:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   - Workbench UI: `http://127.0.0.1:8000`
   - OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Docker Setup

```bash
docker compose up --build
```

### Production Deployment (Render Blueprint)

MemoryMesh includes a [render.yaml](render.yaml) blueprint configured for Docker + managed PostgreSQL, browser session isolation (`X-Workspace-Id`), per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`), and automatic Chroma vector re-sync from PostgreSQL on container restart:

1. Push the repository to GitHub.
2. In Render, choose **New + $\rightarrow$ Blueprint**, connect this repository, and apply `render.yaml`.
3. Add `GEMINI_API_KEY` when prompted for the secret environment variable.
4. Once live, every browser visitor gets an isolated workspace session (`ws-...`), and `/health` reports database & LLM status.

---

## Conflict Demo Walkthrough

MemoryMesh ships with a 7-step intentional conflict scenario (`demo/conflict_scenario.py`) demonstrating temporal replacement, context isolation, refinement, low-trust rejection, disputed claims, and cascading dependency flags:

| Step | Input Claim | Context & Source Reliability | Resolution | Resulting State / Graph Effect |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `Payment gateway uses Stripe v2 in us-east.` | `region=us-east` (`0.95`) | `CREATED` | `active` |
| 2 | `Checkout service depends on payment gateway integration.` | `region=us-east` (`0.90`) | `COEXIST` | `active` with `DEPENDS_ON` edge to step 1 |
| 3 | `Payment gateway uses Adyen SEPA in eu-west.` | `region=eu-west` (`0.92`) | `COEXIST` | `active` (isolated by `region=eu-west`) |
| 4 | `Payment gateway migrated to Stripe v3 in us-east.` | `region=us-east` (`0.97`) | `REPLACE` | `Stripe v2` becomes `historical` (`SUPERSEDES` edge); `checkout_service` flagged `needs_review` |
| 5 | `Payment gateway runs Stripe v3 with 3DS2 enforced in us-east.` | `region=us-east` (`0.93`) | `MODIFY` | Refines `Stripe v3` via `MODIFIES` edge |
| 6 | `Payment gateway uses PayPal Legacy in us-east.` | `region=us-east` (`0.20`) | `REJECT` | Stored as `rejected` with `CONTRADICTS` edge |
| 7 | `Payment gateway uses Braintree Sandbox in us-east.` | `region=us-east` (`0.88`) | `COEXIST` | Marked `disputed` with `CONTRADICTS` edge |

### Run the Demo

- **Workbench UI:** Start the server, open `http://127.0.0.1:8000`, and click **Load Sample** (instant deterministic mode) or **Run via Gemini** (live LLM step-by-step ingestion). Use **Jan 13** / **Jan 23** in the `as_of` bar to time-travel, or switch to **Compare Query** to compare `MemoryMesh` against `Standard Vector Retrieval`.
- **CLI Walkthrough:**
  ```powershell
  python -m demo.run_conflict_demo
  python -m demo.run_conflict_demo --live
  ```
- **API Call:**
  ```bash
  curl -X POST http://127.0.0.1:8000/demo/run \
    -H "Content-Type: application/json" \
    -d '{"reset_first": true, "use_live_llm": false}'
  ```

---

## API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Memory Graph & Conflict Workbench |
| `GET` | `/health` | Database connectivity and active LLM provider check |
| `POST` | `/memories/preview` | Dry-run extraction and conflict classification without mutating storage |
| `POST` | `/memories/ingest` | Extract claims, resolve conflicts, propagate dependencies, and log provenance |
| `GET` | `/memories` | List memories with optional `status`, `subject`, and `as_of` filters |
| `GET` | `/memories/graph` | Return graph nodes and typed edges with optional `as_of` snapshot |
| `GET` | `/memories/export` | Download workspace snapshot and provenance audit report (`json` or `markdown`) |
| `GET` | `/memories/{id}` | Detailed memory record with edges and provenance |
| `GET` | `/memories/{id}/provenance` | Chronological provenance audit trail |
| `POST` | `/memories/{id}/resolve-dependency` | Clear `dependency_flag` and transition `needs_review` memories |
| `POST` | `/memories/{id}/adjudicate` | Accept or reject a `disputed` memory and settle `CONTRADICTS` rivals |
| `POST` | `/query` | Context-aware, temporally grounded retrieval and synthesis |
| `POST` | `/query/compare` | Side-by-side comparison of Standard Vector Retrieval vs. MemoryMesh |
| `POST` | `/demo/run` | Execute an intentional conflict scenario (`payment_gateway`, `company_policy`, `personal_assistant`) |
| `POST` | `/demo/reset` | Clear relational records and Chroma vectors |
| `GET` | `/eval/latest` | Return latest benchmark metrics JSON |
| `POST` | `/eval/run` | Run the evaluation benchmark and return updated metrics and case breakdown |

---

## Testing & Evaluation

Run the automated test suite:
```powershell
pytest -v
```

Run the multi-episode evaluation benchmark (deterministic mode by default, or pass `--live` for live LLM evaluation):
```powershell
python -m eval.run_eval
```

Observed deterministic benchmark results (`eval/latest_report.json`):

| Metric | Result |
| :--- | :--- |
| Conflict Decision Accuracy | `100%` (`11 / 11`) |
| Context Retrieval Accuracy | `100%` (`5 / 5`) |
| Temporal (`as_of`) Accuracy | `100%` (`2 / 2`) |
| Ingest Latency (`p50` / `p95`) | `34.54 ms` / `105.51 ms` |
| Query Latency (`p50` / `p95`) | `10.54 ms` / `12.10 ms` |
