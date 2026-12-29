# app/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.core.config import settings
from app.api.routes import health, analyze, projects
from app.api.v2.router import router as v2_router
from app.api.v2.persistence import initialize_runs_database

# ============================================================
# LIFESPAN: Code that runs on startup and shutdown
# This is where you initialize DB connections, load models, etc.
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_runs_database()
    yield

# ============================================================
# CREATE THE FASTAPI APP
# ============================================================
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.API_VERSION,
    description="Autonomous AI co-founder team for your startup idea",
    lifespan=lifespan,
    # These URLs show the auto-generated API docs
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc UI
)

# ============================================================
# CORS MIDDLEWARE
# This allows your Next.js frontend (localhost:3000) 
# to call this backend (localhost:8000)
# Without this: browser blocks the request
# ============================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # Next.js dev server
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],   # GET, POST, PUT, DELETE, etc.
    allow_headers=["*"],   # Content-Type, Authorization, etc.
)

# ============================================================
# REGISTER ROUTES
# Each router handles a group of related endpoints
# ============================================================
app.include_router(health.router, prefix="/api", tags=["health"])
app.include_router(analyze.router, prefix="/api", tags=["analyze"])
app.include_router(projects.router, prefix="/api", tags=["projects"])
app.include_router(v2_router, prefix="/api/v2", tags=["v2"])