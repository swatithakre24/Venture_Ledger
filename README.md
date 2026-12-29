# Venture Ledger

Venture Ledger is a local web app for exploring a startup idea. Its Next.js
frontend connects to a FastAPI backend that streams analysis from research,
product, finance, risk, and pitch agents and saves completed runs locally.
Completed runs include a feasibility and opportunity report with an executive
summary, evidence and assumptions, customer and market analysis, competitors,
financial feasibility, launch strategy, validation experiments, risks, and a
recommendation. Source links and research dates are shown when available;
unsupported or missing information is identified rather than presented as fact.

## Run on Windows

1. Install **Python 3.11+** and **Node.js 20.9+**.
2. From the project folder, double-click `start.bat` or run it in Command Prompt.
3. Open [http://localhost:3000](http://localhost:3000). The API documentation is
   at [http://localhost:8000/docs](http://localhost:8000/docs).

On first run, the launcher creates a Python virtual environment, installs
backend and frontend dependencies, and creates `backend/.env` from the example
if needed. Leave the API keys blank to start the app and explore the UI; to run
live startup analyses, add your provider credential and `TAVILY_API_KEY` to
`backend/.env`, then restart the backend window. Anthropic remains the primary
provider when configured. Add `GEMINI_API_KEY` to enable Gemini 3.5 Flash-Lite
and Gemini 4 Hydrogen as ordered fallbacks; if Anthropic is not configured,
Flash-Lite becomes primary and Hydrogen is its fallback. The Gemini model IDs
can be overridden with `GEMINI_FLASH_LITE_MODEL` and
`GEMINI_HYDROGEN_MODEL`. For direct Anthropic API access, set
`ANTHROPIC_API_KEY`. For an Anthropic-compatible gateway, set
`ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_BASE_URL`; the token is sent in the
`Authorization: Bearer` header. `ANTHROPIC_MODEL` and optional
`ANTHROPIC_TEMPERATURE` can override the Anthropic model and sampling
temperature. Google's unpaid Gemini tier may use prompts and outputs to improve
its services and allow human review; do not send sensitive or confidential
information using that tier. Keep `.env` private.

To start the services manually:

```powershell
cd backend
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

The frontend uses `NEXT_PUBLIC_API_URL` when set and otherwise connects to
`http://127.0.0.1:8000`. Analysis runs are stored in `backend/runs.sqlite3`.

## Checks

Run the backend tests with:

```powershell
cd backend
.\venv\Scripts\python.exe -m pytest
```

Check the frontend with:

```powershell
cd frontend
npm run lint
npm run build
```
