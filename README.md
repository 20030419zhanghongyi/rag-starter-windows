# Lexing AI Service (Local RAG Demo)

A minimal, reproducible local RAG project.

## What this repo provides
- Ingest markdown documents into a local Chroma vector store
- Query top-k related chunks from the vector store
- Optional FastAPI + Ollama endpoint for generated answers
- Offline-ready embedding for demo (no HuggingFace download required)

## Quickstart (Windows + PowerShell + conda)

1. Create env
```powershell
conda create -n lexing-rag python=3.11 -y
conda activate lexing-rag
```

2. Install dependencies
```powershell
pip install -r requirements.txt
```

3. Configure env vars (optional for local query, required for API token/Ollama overrides)
```powershell
Copy-Item .env.example .env
```

4. Build vector index (ingest)
```powershell
python -m scripts.ingest
```

5. Run retrieval query demo
```powershell
python -m scripts.query "What is this repository for?"
```

Expected result: command prints hit count and matching text chunks from `samples/documents`.

## API mode (optional)

Start server:
```powershell
python -m uvicorn mcp_server.main:app --reload
```

Request:
```powershell
curl "http://127.0.0.1:8000/ask?question=What%20is%20this%20repo&token=dev-token"
```

Notes:
- API calls Ollama. Ensure Ollama is running and model exists.
- You can override `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in `.env`.

## Configuration
- Main config: `configs/policy.yaml`
- Sensitive/local config: `.env` (do not commit)

## Repository structure
```text
configs/            # policy config for chunking/retrieval/vector store
core/               # rag engine + embeddings + ollama client
mcp_server/         # FastAPI service
samples/documents/  # safe public sample docs for demo
scripts/            # ingest/query entry scripts
data/               # local data dir (vector store regenerated locally)
```

## Common errors

1. `ModuleNotFoundError`
- Cause: dependencies not installed in active env.
- Fix: `pip install -r requirements.txt`

2. No hits returned in query
- Cause: ingest not run, or empty docs directory.
- Fix: run `python -m scripts.ingest` first.

3. Ollama connection error in API
- Cause: Ollama not running or model missing.
- Fix: start Ollama and pull/run the configured model.

## Security and privacy
- Do not commit `.env`, vector DB files, cache, or private source documents.
- This repo keeps only `samples/documents` for public reproducibility.
- `data/vector_db` is generated locally from ingest and excluded from git.

## License
MIT (see `LICENSE`)
