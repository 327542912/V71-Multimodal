"""Real audio encoder adapter using a pretrained Transformers audio model."""
from __future__ import annotations

from .hf_base import EncoderOutput, masked_mean, require_transformers, model_device


class AudioAdapter:
    modality = "audio"

    def __init__(self, model_id: str = "facebook/wav2vec2-base", device: str | None = None):
        torch, AutoModel, AutoProcessor, _ = require_transformers()
        self.torch = torch
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        if device:
            self.model.to(device)
        self.model.eval()

    def encode(self, audio, sampling_rate: int = 16000) -> EncoderOutput:
        batch = self.processor(audio, sampling_rate=sampling_rate, return_tensors="pt", padding=True)
        batch = {key: value.to(model_device(self.model)) for key, value in batch.items()}
        with self.torch.no_grad():
            output = self.model(**batch)
            mask = batch.get("attention_mask")
            if mask is not None and output.last_hidden_state.shape[1] != mask.shape[1]:
                mask = None
            vectors = masked_mean(output.last_hidden_state, mask, self.torch)
            vectors = self.torch.nn.functional.normalize(vectors, dim=-1)
        return EncoderOutput("audio", vectors, self.model_id, output)
