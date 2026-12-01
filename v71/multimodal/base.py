"""Modality contracts. Non-text encoders are extension points, not implemented models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ModalityPayload:
    modality: str
    content: Any
    language: str = "und"
    metadata: dict[str, Any] = field(default_factory=dict)


class ModalityAdapter(Protocol):
    modality: str

    def normalize(self, payload: Any, **metadata: Any) -> ModalityPayload:
        ...
