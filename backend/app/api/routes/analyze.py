# app/api/routes/analyze.py — context-chained multi-agent workflow
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel, Field
import json, uuid
from typing import AsyncIterator
from datetime import datetime

from app.core.database import get_db, AsyncSessionLocal
from app.models.db_models import StartupProject, AgentRun, User
from app.models.db_models import ProjectStatus, AgentStatus

# Import all agents
from app.agents.planner import planner_agent
from app.agents.research import research_agent
from app.agents.competitor import competitor_agent
from app.agents.strategy import strategy_agent
from app.agents.finance import finance_agent
from app.agents.tech_arch import tech_arch_agent
from app.agents.pitch import pitch_agent
from app.agents.risk import risk_agent
from app.agents.reflection import reflection_agent

router = APIRouter()


class StartupAnalysisRequest(BaseModel):
    idea: str = Field(min_length=10, max_length=500)
    depth: str = Field(default="full", pattern="^(quick|full|deep)$")


def sse_format(data: dict) -> str:
    """Format data as SSE string for streaming to client."""
    return f"data: {json.dumps(data)}\n\n"


async def run_agent_with_stream(
    agent,
    idea: str,
    context: dict,
    project_id: int,
    db: AsyncSession
):
    """
    Helper — runs one agent, saves to DB, and yields SSE events.
    Returns the agent output for use as context by next agents.
    """

    # Create agent run record
    agent_run = AgentRun(
        project_id=project_id,
        agent_name=agent.agent_name,
        status=AgentStatus.running,
        started_at=datetime.utcnow()
    )
    db.add(agent_run)
    await db.flush()

    # Notify client — agent started
    yield sse_format({
        "type": "agent_start",
        "agent": agent.agent_name,
        "display_name": agent.display_name,
        "task": f"{agent.display_name} is analyzing..."
    })

    # Run the agent
    output = await agent.run(idea, context)

    # Save result to database
    agent_run.status = AgentStatus.completed
    agent_run.output = output.get("summary", "")
    agent_run.structured_output = output
    agent_run.completed_at = datetime.utcnow()
    await db.flush()

    # Notify client — agent completed
    yield sse_format({
        "type": "agent_complete",
        "agent": agent.agent_name,
        "display_name": agent.display_name,
        "output": output.get("summary", "Completed"),
        "structured_data": output
    })


async def stream_agent_workflow(
    project_id: int,
    idea: str,
) -> AsyncIterator[str]:
    """
    Core streaming workflow — runs all 9 agents sequentially.
    Each agent receives previous agents' outputs as context.
    This is "context chaining" — foundation of multi-agent systems.

    IMPORTANT: this generator opens and owns its own DB session.
    It must NOT reuse a request-scoped `Depends(get_db)` session,
    because FastAPI tears that down as soon as the endpoint function
    returns — which happens immediately after StreamingResponse is
    constructed, well before this generator finishes running. Using
    a request-scoped session here would risk "session is closed"
    errors partway through the 9-agent run.
    """

    # Notify client that workflow has started
    yield sse_format({
        "type": "workflow_start",
        "project_id": project_id,
        "idea": idea,
        "total_agents": 9,
        "timestamp": datetime.utcnow().isoformat()
    })

    # Shared context — grows as each agent completes
    context = {}

    # Define agent pipeline in order
    # Each agent feeds into the next via context dict
    pipeline = [
        planner_agent,
        research_agent,
        competitor_agent,
        strategy_agent,
        finance_agent,
        tech_arch_agent,
        pitch_agent,
        risk_agent,
        reflection_agent,   # Last — reviews everything
    ]

    async with AsyncSessionLocal() as db:
        try:
            for agent in pipeline:
                # Run agent and stream its events
                async for chunk in run_agent_with_stream(
                    agent, idea, context, project_id, db
                ):
                    yield chunk

                # After agent completes, add its output to context
                # so the next agent has access to this agent's findings.
                # This is the "relay race" pattern.
                result = await db.execute(
                    select(AgentRun).where(
                        AgentRun.project_id == project_id,
                        AgentRun.agent_name == agent.agent_name
                    ).order_by(AgentRun.started_at.desc())
                )
                last_run = result.scalar_one_or_none()
                if last_run and last_run.structured_output:
                    context[agent.agent_name] = last_run.structured_output

            # Mark project as completed
            result = await db.execute(
                select(StartupProject).where(StartupProject.id == project_id)
            )
            project = result.scalar_one()
            project.status = ProjectStatus.completed
            await db.commit()

            # Notify client — all done!
            yield sse_format({
                "type": "workflow_complete",
                "project_id": project_id,
                "message": "All 9 agents completed! Your startup analysis is ready.",
                "timestamp": datetime.utcnow().isoformat()
            })

        except Exception as e:
            await db.rollback()
            yield sse_format({
                "type": "workflow_error",
                "project_id": project_id,
                "message": str(e),
                "timestamp": datetime.utcnow().isoformat()
            })


@router.post("/analyze/stream")
async def analyze_startup_stream(
    request: StartupAnalysisRequest,
    db: AsyncSession = Depends(get_db)
):
    """Streaming endpoint — returns live SSE updates as agents run."""

    # Find or create demo user
    result = await db.execute(
        select(User).where(User.email == "demo@startup-os.com")
    )
    user = result.scalar_one_or_none()
    if not user:
        user = User(email="demo@startup-os.com", name="Demo User")
        db.add(user)
        await db.flush()

    # Create project record
    project = StartupProject(
        user_id=user.id,
        idea=request.idea,
        public_id=str(uuid.uuid4()),
        status=ProjectStatus.running,
        config={"depth": request.depth}
    )
    db.add(project)
    await db.flush()
    await db.commit()  # commit now — this session ends when the endpoint returns

    project_id = project.id

    return StreamingResponse(
        stream_agent_workflow(project_id, request.idea),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        }
    )


@router.post("/analyze")
async def analyze_startup(
    request: StartupAnalysisRequest,
    db: AsyncSession = Depends(get_db)
):
    """Non-streaming version — returns project ID immediately."""

    result = await db.execute(
        select(User).where(User.email == "demo@startup-os.com")
    )
    user = result.scalar_one_or_none()
    if not user:
        user = User(email="demo@startup-os.com", name="Demo User")
        db.add(user)
        await db.flush()

    project = StartupProject(
        user_id=user.id,
        idea=request.idea,
        public_id=str(uuid.uuid4()),
        status=ProjectStatus.queued,
        config={"depth": request.depth}
    )
    db.add(project)
    await db.flush()

    return {
        "project_id": project.public_id,
        "idea": request.idea,
        "status": "queued",
        "message": "Use /analyze/stream for live updates"
    }
