"""
Database connection and session management for the AI Trading Intelligence System.

Configures synchronous SQLAlchemy 2.0 engine, declarative metadata,
and transactional session management using SQLite.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from loguru import logger
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from database.models import Base

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """
    Get or initialize the singleton SQLAlchemy Engine instance.

    Uses settings.database_url and applies SQLite-specific optimizations
    like check_same_thread=False and pool_pre_ping=True.

    Returns:
        Engine: Initialized SQLAlchemy engine.
    """
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        db_url = settings.database_url

        # Ensure parent directory exists for file-based SQLite database
        if db_url.startswith("sqlite:///"):
            db_file = settings.db_path
            db_file.parent.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured SQLite database directory exists at: {db_file.parent}")

        connect_args = {}
        if db_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        _engine = create_engine(
            db_url,
            connect_args=connect_args,
            pool_pre_ping=True,
            echo=False,
        )
        _session_factory = sessionmaker(
            bind=_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        logger.info(f"Database engine initialized for URL: {db_url}")

    return _engine


def create_tables(engine: Engine | None = None) -> None:
    """
    Create all database tables defined in Base metadata if they do not exist.

    Args:
        engine: Optional SQLAlchemy engine. Defaults to get_engine().
    """
    if engine is None:
        engine = get_engine()

    logger.info("Initializing database schema and creating tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema initialized successfully.")


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    Context manager providing a transactional database session.

    Commits automatically on normal exit, rolls back on exceptions,
    and always closes the session upon exit.

    Yields:
        Session: Active SQLAlchemy session.
    """
    global _session_factory
    if _session_factory is None:
        get_engine()
        assert _session_factory is not None

    session: Session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception as exc:
        session.rollback()
        logger.error(f"Database transaction rolled back due to error: {exc}")
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a transactional database session.

    Yields:
        Session: Active SQLAlchemy session.
    """
    with get_session() as session:
        yield session
