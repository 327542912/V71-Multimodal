from __future__ import annotations

from .base import ModalityPayload


class TextAdapter:
    modality = "text"

    def normalize(self, payload: str, language: str = "und", **metadata: object) -> ModalityPayload:
        if not isinstance(payload, str):
            raise TypeError("TextAdapter expects a string")
        if not payload.strip():
            raise ValueError("Text payload must not be empty")
        if language not in {"zh", "en", "ja", "und"}:
            raise ValueError("language must be zh, en, ja, or und")
        return ModalityPayload("text", payload, language, dict(metadata))
