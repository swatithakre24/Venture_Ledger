# app/api/routes/projects.py
from typing import List

from app.core.database import get_db
from app.models.db_models import StartupProject, User
from app.models.schemas import ProjectCreate, ProjectListResponse, ProjectResponse
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

router = APIRouter()


@router.post("/projects", response_model=ProjectResponse, status_code=201)
async def create_project(
    project_data: ProjectCreate,
    db: AsyncSession = Depends(get_db),  # FastAPI injects DB session here
):
    """
    Depends(get_db) is FastAPI's Dependency Injection.

    FastAPI automatically:
    1. Calls get_db() generator
    2. Passes the session into this function
    3. After function returns, resumes get_db() to commit/close

    You never manually open or close sessions in route functions.
    """

    # For now we use a hardcoded user — auth comes in Phase 6
    # Check if demo user exists, create if not
    result = await db.execute(select(User).where(User.email == "demo@startup-os.com"))
    user = result.scalar_one_or_none()

    if not user:
        user = User(email="demo@startup-os.com", name="Demo User")
        db.add(user)
        await db.flush()  # flush assigns the ID without committing

    # Create the project
    project = StartupProject(
        user_id=user.id, idea=project_data.idea, config={"depth": project_data.depth}
    )
    db.add(project)
    await db.flush()  # get the ID before commit
    result = await db.execute(
        select(StartupProject)
        .options(
            selectinload(StartupProject.agent_runs), selectinload(StartupProject.report)
        )
        .where(StartupProject.id == project.id)
    )
    project = result.scalar_one()

    return project  # Pydantic converts this SQLAlchemy object to JSON


@router.get("/projects", response_model=List[ProjectListResponse])
async def list_projects(
    skip: int = 0, limit: int = 20, db: AsyncSession = Depends(get_db)
):
    """
    Pagination using skip/limit — production standard.
    skip=0, limit=20 → first page
    skip=20, limit=20 → second page
    """
    result = await db.execute(
        select(StartupProject)
        .order_by(desc(StartupProject.created_at))
        .offset(skip)
        .limit(limit)
    )
    projects = result.scalars().all()
    return projects


@router.get("/projects/{public_id}", response_model=ProjectResponse)
async def get_project(public_id: str, db: AsyncSession = Depends(get_db)):
    """
    Note we expose public_id (UUID), not the integer id.
    This prevents enumeration attacks (attacker can't just
    increment 1, 2, 3... to list all projects).
    """
    result = await db.execute(
        select(StartupProject).where(StartupProject.public_id == public_id)
    )
    project = result.scalar_one_or_none()

    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project {public_id} not found",
        )

    return project
