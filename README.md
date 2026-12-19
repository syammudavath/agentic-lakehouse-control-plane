# Local skills-based Agentic AI (Ollama)

One main agent, discoverable `SKILL.md` instructions, and deterministic tools. No separate specialist agents.

## Requirements
- Python 3.10+
- Ollama installed and running, with a model supporting JSON responses (`ollama pull llama3.1`)

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Windows: copy .env.example .env
ollama serve            # if Ollama is not already running
ollama pull llama3.1
python main.py
```
Set environment variables (or edit `.env`; `main.py` loads it without an extra dependency). Use `/skills` to list skills and `/quit` to exit.

## Supported operations
- `Profile the file sales.csv` reads `data/sales.csv` or a supplied path **inside** `DATA_DIR`.
- `Show tables in my SQLite database` uses the database specified by `SQLITE_DB` (must be inside `DATA_DIR`).
- `Run SQL SELECT count(*) FROM orders` executes read-only SQLite queries.
- `Ingest document policy.txt` indexes `.txt`/`.md` documents inside `knowledge/documents` into ChromaDB.
- `What does the policy say about leave?` searches indexed documents and answers with citations.
- `Generate dimensional model recommendations for sales.csv` profiles the file and provides grounded design recommendations, not invented DDL.

The model chooses a skill and a tool from a fixed allowlist; it **cannot** execute arbitrary Python, arbitrary shell commands, web requests, or write SQL. No autonomous SQL generation/execution: the user must supply a SELECT statement. SQL is limited to one SELECT/WITH query, enforced using SQLite `query_only` and a read-only connection. The RAG answer includes retrieved source identifiers; it cannot guarantee that every claim is true. Validation rejects fabricated citation identifiers and unsupported tool selection, but is not a formal factual proof.

## Files
- `instructions/`: global safety and hallucination rules
- `skills/*/SKILL.md`: discoverable skills
- `core/`: agent, registry, LLM client, tool dispatch, validators
- `tools/`: safe file profiling, SQLite query, Chroma retrieval
- `tests/`: offline tests

## Environment
`OLLAMA_URL`, `OLLAMA_MODEL`, `DATA_DIR`, `CHROMA_DIR`, `SQLITE_DB` (optional). For security, keep Ollama on localhost. Do not expose this demo directly as a public service.

## Tests
```bash
pytest -q
```

## Limitations
- One tool call per turn; no multi-step planning loop.
- No web search or Python code execution by design.
- ChromaDB embeddings use its default embedding function, which may download a model on first use; initial indexing may require internet access.
- The SQL query validator is intentionally conservative; complex SQL may be rejected.

---

## Live Control Plane & Telemetry Screenshots

### 1. Executive Control Plane & Live End-to-End Pipeline Topology
![Executive Control Plane](assets/dashboard_overview.png)

### 2. Real-Time Pipeline Stagger Detection & Databricks Workflows Matrix
![Stagger Detection & Workflows Matrix](assets/stagger_matrix.png)

### 3. Historical Run Telemetry & Termination Audit Log
![Historical Run Log](assets/historical_logs.png)
