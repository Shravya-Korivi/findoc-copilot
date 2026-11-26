# FinDoc Copilot

FinDoc Copilot is a minimal RAG document Q&A application. Upload financial PDFs
(invoices, bank statements, financial reports), store Gemini embeddings in a
persistent ChromaDB database, and stream grounded answers with source citations
over Server-Sent Events (SSE).


## Live Demo

- **Web App (Vercel):** https://findoc-copilot1.vercel.app
- **API Docs (Render):** https://findoc-copilot.onrender.com/docs

*(Note: The backend runs on Render's free tier, so the first request after inactivity may take 30–50 seconds to wake up.)*

## Architecture

- **Backend**: Python 3.11, FastAPI, `pypdf`, ChromaDB, `google-genai` (`gemini-embedding-001` + `gemini-3.5-flash-lite` with model fallback)
- **Frontend**: React + Vite, plain CSS, `fetch` + `ReadableStream` SSE reader
- **Security**: `X-API-Key` header protection on `/upload` and `/chat`, PDF MIME/magic-byte/size validation, CORS allowlist
- **DevOps**: Dockerfiles, `docker-compose.yml`, GitHub Actions CI (`pytest` + `vite build`)

## Run Locally

### 1. Backend

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

Start the API from the repository root:

```powershell
uvicorn app.main:app --app-dir backend --reload
```

API runs at `http://localhost:8000` (docs at `http://localhost:8000/docs`).

### 2. Frontend

```powershell
cd frontend
copy .env.example .env
# Ensure VITE_API_KEY matches API_KEY in the root .env
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`.

## Run Tests

Backend tests mock Gemini and ChromaDB calls:

```powershell
cd backend
pytest -v
```

## Run with Docker Compose

Ensure `.env` exists in the repository root, then run:

```powershell
docker compose up --build
```

- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`
- ChromaDB persistence: `./chroma`

## CI/CD

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request to `main`:
1. Installs backend dependencies and runs `pytest -v`.
2. Installs frontend dependencies and runs `npm run build`.

## Cloud Deployment

1. **Backend (Render / Railway / Fly.io)**:
   - Deploy `backend/Dockerfile` as a Web Service on port `8000`.
   - Attach a persistent disk mounted at `/app/chroma` and set `CHROMA_PATH=/app/chroma`.
   - Set env vars: `GEMINI_API_KEY`, `API_KEY`, and `ALLOWED_ORIGINS=https://<your-frontend-domain>`.
2. **Frontend (Vercel / Netlify)**:
   - Set root directory to `frontend`, build command `npm run build`, output directory `dist`.
   - Set env vars: `VITE_API_BASE_URL=https://<your-backend-domain>` and `VITE_API_KEY=<same-API_KEY>`.
