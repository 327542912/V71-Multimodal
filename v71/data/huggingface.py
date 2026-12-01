"""Streaming public Hugging Face dataset access with an explicit license gate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class DatasetLicenseError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetCardInfo:
    dataset_id: str
    license_id: str | None
    private: bool | None
    gated: bool | None
    card_data: dict[str, Any]


DEFAULT_TRAINING_LICENSES = {
    "cc0-1.0", "cc-by-4.0", "cc-by-3.0", "mit", "apache-2.0",
    "bsd-3-clause", "bsd-2-clause", "isc",
}


def inspect_hf_dataset(dataset_id: str, token: str | None = None) -> DatasetCardInfo:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("Install huggingface_hub: pip install huggingface_hub") from exc
    info = HfApi().dataset_info(dataset_id, token=token)
    card_data = dict(info.card_data) if info.card_data else {}
    return DatasetCardInfo(dataset_id, card_data.get("license"),
                           getattr(info, "private", None), getattr(info, "gated", None), card_data)


def stream_hf_dataset(
    dataset_id: str, *, split: str = "train", config: str | None = None,
    token: str | None = None, license_id: str | None = None,
    allowed_licenses: set[str] | None = None, streaming: bool = True,
):
    """Stream a dataset only after its declared license passes an explicit allowlist.

    Unknown, missing, gated, non-commercial and research-only terms are rejected by
    default. Custom allowlists require an explicit caller decision after review.
    """
    info = inspect_hf_dataset(dataset_id, token=token)
    declared = (license_id or info.license_id or "").strip().lower()
    allowed = allowed_licenses if allowed_licenses is not None else DEFAULT_TRAINING_LICENSES
    if not declared:
        raise DatasetLicenseError(f"{dataset_id} has no declared license; manual review required")
    if declared not in {item.lower() for item in allowed}:
        raise DatasetLicenseError(f"License {declared!r} is not approved for this training run")
    if info.gated:
        raise DatasetLicenseError(f"{dataset_id} is gated; review access terms separately")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('Install dataset support with: pip install -e ".[data]"') from exc
    kwargs = {"split": split, "streaming": streaming, "token": token}
    if config is not None:
        return load_dataset(dataset_id, config, **kwargs)
    return load_dataset(dataset_id, **kwargs)
