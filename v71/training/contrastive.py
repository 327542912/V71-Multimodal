"""Minimal symmetric contrastive objective for paired modality encoders."""
from __future__ import annotations


def symmetric_info_nce(left, right, temperature: float = 0.07):
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Install PyTorch to train multimodal encoders") from exc
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("left and right must be [batch, dim] tensors with matching shapes")
    if left.shape[0] < 2:
        raise ValueError("contrastive training requires batch size >= 2")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    left, right = F.normalize(left, dim=-1), F.normalize(right, dim=-1)
    logits = left @ right.T / temperature
    labels = torch.arange(left.shape[0], device=left.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def train_paired_batch(left_encoder, right_encoder, left_batch, right_batch, optimizer, temperature=0.07):
    """One optimization step; both encoders must expose .model and .encode()."""
    left_encoder.model.train()
    right_encoder.model.train()
    optimizer.zero_grad(set_to_none=True)
    left = left_encoder.encode(left_batch).embeddings
    right = right_encoder.encode(right_batch).embeddings
    loss = symmetric_info_nce(left, right, temperature)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())
