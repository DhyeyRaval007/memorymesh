from collections.abc import Generator

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def normalize_database_url(database_url: str) -> str:
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://") :]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://") :]
    return database_url


def create_db_engine(database_url: str) -> Engine:
    normalized = normalize_database_url(database_url)
    connect_args = {"check_same_thread": False} if normalized.startswith("sqlite") else {}
    return create_engine(normalized, pool_pre_ping=True, connect_args=connect_args)


_settings = get_settings()
engine = create_db_engine(_settings.database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine: Engine | None = None) -> None:
    import app.db.models

    tgt = target_engine or engine
    Base.metadata.create_all(bind=tgt)

    inspector = inspect(tgt)
    if "memories" in inspector.get_table_names():
        columns = {col["name"] for col in inspector.get_columns("memories")}
        if "workspace_id" not in columns:
            with tgt.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE memories ADD COLUMN workspace_id VARCHAR(64) NOT NULL DEFAULT 'default'"
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_memories_workspace_id ON memories (workspace_id)"
                    )
                )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
