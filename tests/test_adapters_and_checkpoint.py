import json

import pytest

from v71.multimodal.text import TextAdapter
from v71.multimodal.image import ImageAdapter
from v71.training.checkpoint import atomic_write_json


def test_text_adapter():
    payload = TextAdapter().normalize("こんにちは", language="ja", source="unit-test")
    assert payload.modality == "text"
    assert payload.language == "ja"


def test_image_adapter_normalizes_without_loading_model():
    adapter = ImageAdapter()
    payload = adapter.normalize(b"image-bytes", source="unit-test")
    assert payload.modality == "image"
    assert payload.content == b"image-bytes"
    assert adapter.model is None


def test_image_adapter_rejects_empty_payload():
    with pytest.raises(ValueError):
        ImageAdapter().normalize(None)


def test_atomic_json_supports_array_like_values(tmp_path):
    class ArrayLike:
        def tolist(self):
            return [1, 2, 3]

    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"rng": ArrayLike()})
    assert json.loads(target.read_text()) == {"rng": [1, 2, 3]}
