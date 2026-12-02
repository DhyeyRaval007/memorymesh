"""Relational and graph ORM models for structured memory, edges, and provenance."""

from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    """Return a string UUID4 identifier."""
    return str(uuid4())


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    HISTORICAL = "historical"
    REJECTED = "rejected"
    DISPUTED = "disputed"
    NEEDS_REVIEW = "needs_review"


class EdgeType(StrEnum):
    SUPERSEDES = "SUPERSEDES"
    CONTRADICTS = "CONTRADICTS"
    MODIFIES = "MODIFIES"
    DEPENDS_ON = "DEPENDS_ON"
    CORROBORATES = "CORROBORATES"


class ProvenanceAction(StrEnum):
    CREATED = "CREATED"
    REPLACED = "REPLACED"
    MODIFIED = "MODIFIED"
    COEXISTED = "COEXISTED"
    REJECTED = "REJECTED"
    FLAGGED = "FLAGGED"


ContextDictType = JSON().with_variant(JSONB, "postgresql")


class Memory(Base):
    """Atomic memory unit with temporal validity, confidence, and context."""

    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    subject: Mapped[str] = mapped_column(String(255), index=True)
    predicate: Mapped[str] = mapped_column(String(255), index=True)
    object_value: Mapped[str] = mapped_column(Text)
    claim_text: Mapped[str] = mapped_column(Text)
    context: Mapped[dict] = mapped_column(ContextDictType, default=dict)
    status: Mapped[str] = mapped_column(String(32), index=True, default=MemoryStatus.ACTIVE.value)
    confidence: Mapped[float] = mapped_column(Float, default=0.85)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dependency_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
    )

    provenance_logs: Mapped[list["ProvenanceLog"]] = relationship(
        back_populates="memory",
        cascade="all, delete-orphan",
        order_by="ProvenanceLog.timestamp.asc()",
    )
    outgoing_edges: Mapped[list["MemoryEdge"]] = relationship(
        foreign_keys="MemoryEdge.source_id",
        back_populates="source_memory",
        cascade="all, delete-orphan",
    )
    incoming_edges: Mapped[list["MemoryEdge"]] = relationship(
        foreign_keys="MemoryEdge.target_id",
        back_populates="target_memory",
        cascade="all, delete-orphan",
    )


class MemoryEdge(Base):
    """Directed relationship between two memories in the memory graph."""

    __tablename__ = "memory_edges"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("memories.id", ondelete="CASCADE"),
        index=True,
    )
    target_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("memories.id", ondelete="CASCADE"),
        index=True,
    )
    relation_type: Mapped[str] = mapped_column(String(32), index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    source_memory: Mapped[Memory] = relationship(
        foreign_keys=[source_id],
        back_populates="outgoing_edges",
    )
    target_memory: Mapped[Memory] = relationship(
        foreign_keys=[target_id],
        back_populates="incoming_edges",
    )


class ProvenanceLog(Base):
    """Audit trail recording source attribution and memory state transitions."""

    __tablename__ = "provenance_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    memory_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("memories.id", ondelete="CASCADE"),
        index=True,
    )
    source_name: Mapped[str] = mapped_column(String(255))
    source_reliability: Mapped[float] = mapped_column(Float, default=0.8)
    raw_input: Mapped[str] = mapped_column(Text)
    action_taken: Mapped[str] = mapped_column(String(32))
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    memory: Mapped[Memory] = relationship(back_populates="provenance_logs")
