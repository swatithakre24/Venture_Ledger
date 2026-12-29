from app.core.config import settings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

# ============================================================
# THE ENGINE — the actual connection to PostgreSQL
#
# Think of it like a phone line to the database.
# create_async_engine sets up that line using asyncpg driver.
#
# pool_size=10 means: keep 10 connections ready at all times
# max_overflow=20 means: allow 20 extra connections during spikes
# pool_pre_ping=True means: check if connection alive before using
# ============================================================

engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,  # logs all SQL queries if debug=true
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,  # avoids "connection already closed" errors
)

# ============================================================
# THE SESSION FACTORY — creates database "conversations"
#
# A Session is like opening a conversation with the database.
# You make changes, then commit() to save, or rollback() to undo.
# expire_on_commit=False means: objects stay usable after commit
# ============================================================

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ============================================================
# BASE CLASS — all our ORM models will inherit from this
# SQLAlchemy uses this to track all your table definitions
# ============================================================
class Base(DeclarativeBase):
    pass


# ============================================================
# DEPENDENCY — FastAPI will inject this into every route
# that needs database access
#
# "async with" ensures the session is ALWAYS closed after use,
# even if an exception occurs. No connection leaks.
# ============================================================


async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
