# app/api/routes/health.py
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    """
    Pydantic model = defines the SHAPE of our response.
    FastAPI auto-generates JSON schema from this.
    If we return wrong types, FastAPI catches it.
    """

    status: str
    timestamp: str
    version: str
    services: dict


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    WHY does every production API need this?
    - Load balancers ping /health to know if app is alive
    - Docker/Kubernetes uses it for container health
    - Monitoring systems track uptime via this
    - Developers check it first when debugging
    """
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        version="1.0.0",
        services={
            "database": "checking...",  # we'll fill this later
            "llm": "checking...",
            "vector_db": "checking...",
        },
    )
