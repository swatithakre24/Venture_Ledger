# app/models/schemas.py
from pydantic import BaseModel, EmailStr, Field, ConfigDict
from datetime import datetime
from typing import Optional, List
from app.models.db_models import ProjectStatus, AgentStatus

# ============================================================
# USER SCHEMAS
# ============================================================

class UserCreate(BaseModel):
    """What the API receives when creating a user."""
    email: EmailStr                    # Pydantic validates email format
    name: str = Field(min_length=2, max_length=100)
    password: str = Field(min_length=8)

class UserResponse(BaseModel):
    """What the API returns — notice: NO password field."""
    id: int
    email: str
    name: str
    is_active: bool
    created_at: datetime

    # model_config tells Pydantic to read from SQLAlchemy objects
    # Without this, Pydantic can't read SQLAlchemy model attributes
    model_config = ConfigDict(from_attributes=True)

# ============================================================
# PROJECT SCHEMAS
# ============================================================

class ProjectCreate(BaseModel):
    """Incoming request to start a new analysis."""
    idea: str = Field(
        min_length=10,
        max_length=500,
        examples=["AI SaaS platform for Indian restaurants"]
    )
    depth: str = Field(default="full", pattern="^(quick|full|deep)$")

class AgentRunResponse(BaseModel):
    id: int
    agent_name: str
    status: AgentStatus
    output: Optional[str] = None
    tokens_used: Optional[int] = None
    duration_seconds: Optional[float] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

class ReportResponse(BaseModel):
    id: int
    content: Optional[str] = None
    sections: Optional[dict] = None
    startup_score: Optional[float] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

class ProjectResponse(BaseModel):
    """Full project with all nested data."""
    id: int
    public_id: str
    idea: str
    title: Optional[str]
    status: ProjectStatus
    created_at: datetime
    agent_runs: List[AgentRunResponse] = []
    report: Optional[ReportResponse] = None

    model_config = ConfigDict(from_attributes=True)

class ProjectListResponse(BaseModel):
    """Lightweight version — used in list views."""
    id: int
    public_id: str
    idea: str
    status: ProjectStatus
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)