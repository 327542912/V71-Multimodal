"""Text input and real pretrained text encoder."""
from __future__ import annotations

from .base import ModalityPayload
from .hf_base import EncoderOutput, masked_mean, require_transformers, model_device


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


class HFTextEncoder:
    """Loads a pretrained multilingual text encoder (XLM-RoBERTa by default)."""

    def __init__(self, model_id: str = "FacebookAI/xlm-roberta-base", device: str | None = None):
        torch, AutoModel, _, AutoTokenizer = require_transformers()
        self.torch = torch
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        if device:
            self.model.to(device)
        self.model.eval()

    def encode(self, texts: str | list[str], max_length: int = 512) -> EncoderOutput:
        items = [texts] if isinstance(texts, str) else texts
        batch = self.tokenizer(items, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        batch = {key: value.to(model_device(self.model)) for key, value in batch.items()}
        with self.torch.no_grad():
            output = self.model(**batch)
            pooled = masked_mean(output.last_hidden_state, batch.get("attention_mask"), self.torch)
            pooled = self.torch.nn.functional.normalize(pooled, dim=-1)
        return EncoderOutput("text", pooled, self.model_id, output)
