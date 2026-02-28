import logging
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import declarative_base

from api.config import settings

logger = logging.getLogger(__name__)

# Use SQLite for local development so we don't block on PostgreSQL setup
# Vercel Serverless environment is read-only except for /tmp
DATABASE_URL = "sqlite+aiosqlite:////tmp/finaccess.db" 

# Replace asyncpg part with aiosqlite if we are using sqlite
# This handles the tip: "If PostgreSQL setup is taking too long, use SQLite with aiosqlite as a drop-in"
if "sqlite" in DATABASE_URL:
    engine = create_async_engine(DATABASE_URL, echo=False)
else:
    engine = create_async_engine(settings.DATABASE_URL, echo=False)

AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()

async def init_db():
    logger.info("Initializing database schema...")
    # Import models here to ensure they are registered with Base before create_all
    import db.models  # noqa
    async with engine.begin() as conn:
        try:
            await conn.run_sync(Base.metadata.create_all)
            logger.info("Database schema initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize DB tables: {e}")

async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
