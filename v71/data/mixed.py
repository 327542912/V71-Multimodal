"""Mix local files and public Hugging Face text streams."""
from __future__ import annotations
from itertools import zip_longest
from typing import Iterable, Iterator
from v71.data.local import iter_text_files
from v71.data.huggingface import stream_hf_dataset

def iter_hf_text(dataset_id: str, *, split: str = "train", config: str | None = None,
                 license_id: str | None = None, token: str | None = None):
    dataset = stream_hf_dataset(dataset_id, split=split, config=config,
                                license_id=license_id, token=token, streaming=True)
    for row in dataset:
        if not isinstance(row, dict):
            continue
        value = next((row.get(k) for k in ("text", "content", "body", "sentence") if isinstance(row.get(k), str)), None)
        if value and value.strip():
            yield value

def iter_mixed_text(local_paths: Iterable[str] = (), hf_specs: Iterable[dict] = ()) -> Iterator[str]:
    """Round-robin sources to avoid one large corpus starving smaller sources."""
    sources = []
    if local_paths:
        sources.append((text for _, text in iter_text_files(local_paths)))
    for spec in hf_specs:
        sources.append(iter_hf_text(**spec))
    sentinel = object()
    for batch in zip_longest(*sources, fillvalue=sentinel):
        for item in batch:
            if item is not sentinel:
                yield item
