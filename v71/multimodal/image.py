"""Lazy CLIP image encoder plus dependency-light image payload normalization."""
from __future__ import annotations

from .base import ModalityPayload
from .hf_base import EncoderOutput, model_device, require_transformers


class ImageAdapter:
    modality = "image"

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None):
        # Do not download model weights or import Pillow at construction time.
        # This keeps the core V71 package and its tests usable on Termux.
        self.model_id = model_id
        self.device = device
        self.torch = None
        self.processor = None
        self.model = None

    def normalize(self, payload, **metadata) -> ModalityPayload:
        if payload is None:
            raise ValueError("Image payload must not be None")
        return ModalityPayload("image", payload, "und", dict(metadata))

    def _ensure_loaded(self):
        if self.model is not None:
            return
        torch, _, AutoProcessor, _ = require_transformers()
        try:
            from transformers import CLIPModel
            processor = AutoProcessor.from_pretrained(self.model_id)
            model = CLIPModel.from_pretrained(self.model_id)
        except ImportError as exc:
            raise ImportError(
                "CLIP image encoding requires Pillow and the optional neural dependencies. "
                'Install Pillow and a compatible PyTorch/Transformers build; on Termux, '
                "image encoding may need to run on a desktop or server."
            ) from exc
        if self.device:
            model.to(self.device)
        model.eval()
        self.torch, self.processor, self.model = torch, processor, model

    def encode(self, images) -> EncoderOutput:
        self._ensure_loaded()
        batch = self.processor(images=images, return_tensors="pt")
        batch = {key: value.to(model_device(self.model)) for key, value in batch.items()}
        with self.torch.no_grad():
            vectors = self.model.get_image_features(**batch)
            vectors = self.torch.nn.functional.normalize(vectors, dim=-1)
        return EncoderOutput("image", vectors, self.model_id)
