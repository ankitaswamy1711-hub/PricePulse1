"""Database engine, session management, and initialization helpers."""

from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import DB_PATH
from src.database.models import Base


def get_engine(db_path: Optional[Path] = None):
    """Create a SQLAlchemy engine pointing to the SQLite database."""
    target = Path(db_path) if db_path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        f"sqlite:///{target}",
        connect_args={"check_same_thread": False},
        future=True,
    )


ENGINE = get_engine()
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False, future=True)


def init_db(engine=None) -> None:
    """Create all database tables if they do not exist."""
    target_engine = engine or ENGINE
    Base.metadata.create_all(bind=target_engine)


@contextmanager
def get_db_session(session_factory=None) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session context manager."""
    factory = session_factory or SessionLocal
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
