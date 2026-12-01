"""Real image encoder adapter based on Hugging Face Transformers CLIP."""
from __future__ import annotations

from .hf_base import EncoderOutput, require_transformers, model_device


class ImageAdapter:
    modality = "image"

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None):
        torch, _, AutoProcessor, _ = require_transformers()
        from transformers import CLIPModel
        self.torch = torch
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id)
        if device:
            self.model.to(device)
        self.model.eval()

    def encode(self, images) -> EncoderOutput:
        batch = self.processor(images=images, return_tensors="pt")
        batch = {key: value.to(model_device(self.model)) for key, value in batch.items()}
        with self.torch.no_grad():
            vectors = self.model.get_image_features(**batch)
            vectors = self.torch.nn.functional.normalize(vectors, dim=-1)
        return EncoderOutput("image", vectors, self.model_id)
