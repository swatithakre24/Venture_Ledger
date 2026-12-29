import enum
import uuid
from datetime import datetime
from typing import List, Optional

from app.core.database import Base
from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

# ============================================================
# ENUMS — controlled vocabulary for status fields
# Using Python enums + SQLAlchemy enum = database-level
# constraint. Can't accidentally store "runing" (typo).
# ============================================================


class ProjectStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class AgentStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"
    skipped = "skipped"


# ============================================================
# USER TABLE
#
# Mapped[type] = SQLAlchemy 2.0 style type annotations.
# mapped_column() replaces the old Column() syntax.
# Optional[str] means the column can be NULL in database.
# ============================================================


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # unique=True creates a database-level UNIQUE constraint
    # index=True creates a B-tree index for fast lookups
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)

    # hashed_password stores bcrypt hash, NEVER plaintext
    hashed_password: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # server_default=func.now() means PostgreSQL sets this,
    # not Python. More reliable for distributed systems.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # --------------------------------------------------------
    # RELATIONSHIP — tells SQLAlchemy how tables connect.
    # "User has many StartupProjects"
    # back_populates creates the reverse link on StartupProject
    # lazy="selectin" means: load related projects automatically
    # in a single additional SELECT (not N+1 queries)
    # --------------------------------------------------------
    projects: Mapped[List["StartupProject"]] = relationship(
        "StartupProject",
        back_populates="user",
        cascade="all, delete-orphan",  # deleting user deletes their projects
    )

    def __repr__(self):
        return f"<User id={self.id} email={self.email}>"


# ============================================================
# STARTUP PROJECT TABLE
# Central entity — everything else links back to this
# ============================================================


class StartupProject(Base):
    __tablename__ = "startup_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # UUID as public-facing ID (never expose integer IDs to API)
    # Reason: sequential IDs leak business info (how many users, etc.)
    public_id: Mapped[str] = mapped_column(
        String(36), default=lambda: str(uuid.uuid4()), unique=True, index=True
    )

    # FOREIGN KEY — this is the "relation" in relational database.
    # ForeignKey("users.id") means: this value MUST exist in users.id
    # If you try to insert project for non-existent user — database rejects it
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    idea: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    status: Mapped[ProjectStatus] = mapped_column(
        SAEnum(ProjectStatus), default=ProjectStatus.queued, nullable=False
    )

    # JSON column — store arbitrary structured data
    # PostgreSQL has native JSONB support (indexed JSON)
    # Good for: config, metadata, agent parameters
    config: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="projects")

    agent_runs: Mapped[List["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="project",
        cascade="all, delete-orphan",
        order_by="AgentRun.started_at",
    )

    report: Mapped[Optional["Report"]] = relationship(
        "Report",
        back_populates="project",
        uselist=False,  # One-to-one relationship
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<StartupProject id={self.id} idea='{self.idea[:30]}...'>"


# ============================================================
# AGENT RUN TABLE
# Tracks every agent execution — what ran, what it output,
# how long it took. Critical for debugging + observability.
# ============================================================
class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("startup_projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Which agent ran? e.g. "research", "finance", "pitch"
    agent_name: Mapped[str] = mapped_column(String(50), nullable=False, index=True)

    status: Mapped[AgentStatus] = mapped_column(
        SAEnum(AgentStatus), default=AgentStatus.pending
    )

    # The actual output from the agent (can be large)
    output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Structured output stored as JSON for easy querying
    structured_output: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Performance tracking
    tokens_used: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Error tracking
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)

    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    project: Mapped["StartupProject"] = relationship(
        "StartupProject", back_populates="agent_runs"
    )


# ============================================================
# REPORT TABLE
# The final output — one per project
# ============================================================
class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("startup_projects.id", ondelete="CASCADE"),
        unique=True,  # One report per project
        nullable=False,
    )
    # Full markdown report
    content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Structured sections stored as JSON
    sections: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # AI-generated startup score out of 100
    startup_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Path to generated PDF (if any)
    pdf_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    project: Mapped["StartupProject"] = relationship(
        "StartupProject", back_populates="report"
    )


# ============================================================
# MEMORY TABLE
# AI agents need memory — what has the user told them before?
# What context should persist across sessions?
# This is the foundation of our memory system (Phase 4)
# ============================================================
class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    # What type of memory? "preference", "context", "feedback"
    memory_type: Mapped[str] = mapped_column(String(50), nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Importance score 0.0 to 1.0 — used for memory pruning
    # Low importance memories get deleted when context window fills
    importance: Mapped[float] = mapped_column(Float, default=0.5)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
