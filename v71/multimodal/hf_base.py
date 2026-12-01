"""Shared Hugging Face model adapter utilities.

Install optional dependencies with: pip install -e ".[multimodal]"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EncoderOutput:
    modality: str
    embeddings: Any
    model_id: str
    raw_output: Any = None


def require_transformers():
    try:
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Real pretrained encoders require the optional dependencies. "
            'Install with: pip install -e ".[multimodal]"'
        ) from exc
    return torch, AutoModel, AutoProcessor, AutoTokenizer


def masked_mean(hidden, mask, torch):
    if mask is None:
        return hidden.mean(dim=1)
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


def model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"
