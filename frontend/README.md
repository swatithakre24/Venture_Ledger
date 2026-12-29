# Venture Ledger frontend

The frontend is a Next.js app that connects to the Venture Ledger FastAPI
backend. For the quickest way to run both services on Windows, see the
[project README](../README.md).

## Requirements

- Node.js 20.9 or later
- The Venture Ledger backend running at `http://127.0.0.1:8000`

## Run the frontend

From this directory, install dependencies and start the development server:

```powershell
npm ci
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Keep the backend running
in a separate terminal; the UI needs it to load saved analyses and run new
ones.

The app connects to `http://127.0.0.1:8000` by default. To use a backend at a
different URL, set `NEXT_PUBLIC_API_URL` before starting Next.js:

```powershell
$env:NEXT_PUBLIC_API_URL = "http://127.0.0.1:8000"
npm run dev
```

## Other commands

```powershell
npm run lint
npm run build
npm start
```

`npm start` serves the production build; run `npm run build` first.
