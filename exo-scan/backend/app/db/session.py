"""PostgreSQL session factory and health probe utilities."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from app.config import get_settings

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session, sessionmaker

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


def create_db_engine(database_url: str | None = None):
    if not SQLALCHEMY_AVAILABLE:
        raise RuntimeError("SQLAlchemy is not installed. Run pip install -r requirements.txt")
    url = (database_url if database_url is not None else get_settings().database_url).strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    return create_engine(url, pool_pre_ping=True, future=True)


@contextmanager
def get_db_session(database_url: str | None = None) -> Generator[Session, None, None]:
    engine = create_db_engine(database_url)
    session_local = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = session_local()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_connection(database_url: str | None = None) -> bool:
    if not SQLALCHEMY_AVAILABLE:
        return False
    try:
        engine = create_db_engine(database_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
