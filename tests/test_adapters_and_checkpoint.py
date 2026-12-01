import json

import pytest

from v71.multimodal.text import TextAdapter
from v71.multimodal.image import ImageAdapter
from v71.training.checkpoint import atomic_write_json


def test_text_adapter():
    payload = TextAdapter().normalize("こんにちは", language="ja", source="unit-test")
    assert payload.modality == "text"
    assert payload.language == "ja"


def test_image_adapter_is_explicitly_unimplemented():
    with pytest.raises(NotImplementedError):
        ImageAdapter().normalize(b"image-bytes")


def test_atomic_json_supports_array_like_values(tmp_path):
    class ArrayLike:
        def tolist(self):
            return [1, 2, 3]

    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"rng": ArrayLike()})
    assert json.loads(target.read_text()) == {"rng": [1, 2, 3]}
