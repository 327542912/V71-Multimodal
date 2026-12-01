"""Typed state objects for the coupled Xiang -> Shu -> Li evolution cycle."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


SUPPORTED_LANGUAGES = {"zh", "en", "ja", "und"}


@dataclass(frozen=True)
class Evidence:
    content: str
    language: str = "und"
    source: str = "unspecified"
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    evidence_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Evidence content must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"language must be one of {sorted(SUPPORTED_LANGUAGES)}")


@dataclass(frozen=True)
class XiangState:
    observations: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    features: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShuState:
    values: dict[str, float] = field(default_factory=dict)
    evidence_count: int = 0


@dataclass(frozen=True)
class LiState:
    judgment: str = "insufficient evidence"
    confidence: float = 0.0
    rationale: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage:
    object_id: str
    stage_index: int
    parent_stage_id: str | None
    stage_id: str
    evidence: tuple[Evidence, ...]
    xiang: XiangState
    shu: ShuState
    li: LiState
    branch_ids: tuple[str, ...] = ()
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class ObjectHistory:
    object_id: str
    stages: list[Stage] = field(default_factory=list)
    # Conflict branches are retained rather than silently replacing prior judgments.
    branches: dict[str, list[Stage]] = field(default_factory=dict)

    @property
    def current(self) -> Stage | None:
        return self.stages[-1] if self.stages else None
