"""Real video encoder adapter based on a pretrained VideoMAE model."""
from __future__ import annotations

from .hf_base import EncoderOutput, masked_mean, require_transformers, model_device


class VideoAdapter:
    modality = "video"

    def __init__(self, model_id: str = "MCG-NJU/videomae-base", device: str | None = None):
        torch, AutoModel, AutoProcessor, _ = require_transformers()
        self.torch = torch
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        if device:
            self.model.to(device)
        self.model.eval()

    def encode(self, clips) -> EncoderOutput:
        """Encode a batch of clips; each clip is a list of sampled RGB frames."""
        batch = self.processor(clips, return_tensors="pt")
        batch = {key: value.to(model_device(self.model)) for key, value in batch.items()}
        with self.torch.no_grad():
            output = self.model(**batch)
            vectors = masked_mean(output.last_hidden_state, None, self.torch)
            vectors = self.torch.nn.functional.normalize(vectors, dim=-1)
        return EncoderOutput("video", vectors, self.model_id, output)
