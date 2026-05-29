import os
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from pathlib import Path
from typing import AsyncGenerator

_factory = None


def _build_factory():
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        engine = create_async_engine(db_url, echo=False, pool_size=5)
        return async_sessionmaker(bind=engine, expire_on_commit=False)

    from churn.config.loader import ConfigLoader
    from churn.config.schemas import DBConfig

    path = Path("configs/database.yaml")
    loader = ConfigLoader(base_path=path.parent)
    data = loader._read_yaml(path.name)
    config = DBConfig(**data)

    engine = create_async_engine(
        config.database.url,
        echo=config.database.echo,
        pool_size=config.database.pool_size,
    )
    return async_sessionmaker(bind=engine, expire_on_commit=False)


def _get_factory():
    global _factory
    if _factory is None:
        _factory = _build_factory()
    return _factory


def AsyncSessionLocal():
    """Returns an async session context manager. Usage: async with AsyncSessionLocal() as s:"""
    return _get_factory()()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for DB sessions with automatic rollback on error."""
    async with _get_factory()() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
