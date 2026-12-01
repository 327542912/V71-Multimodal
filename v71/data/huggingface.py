"""Streaming public Hugging Face dataset access with a declared-license gate."""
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
    raw_card = info.card_data
    card_data = raw_card.to_dict() if raw_card and hasattr(raw_card, "to_dict") else (dict(raw_card) if raw_card else {})
    return DatasetCardInfo(dataset_id, card_data.get("license"),
                           getattr(info, "private", None), getattr(info, "gated", None), card_data)

def stream_hf_dataset(dataset_id: str, *, split: str = "train", config: str | None = None,
                      token: str | None = None, license_id: str | None = None,
                      allowed_licenses: set[str] | None = None, streaming: bool = True):
    """Stream only if the dataset card's own declared license passes the allowlist.

    license_id is an expected value supplied by the caller, never an override.
    A dataset card/license field is only a first screening gate, not legal advice
    or proof that every underlying item is cleared for model training.
    """
    info = inspect_hf_dataset(dataset_id, token=token)
    declared = (info.license_id or "").strip().lower()
    expected = (license_id or "").strip().lower()
    if expected and expected != declared:
        raise DatasetLicenseError(f"Expected license {expected!r} does not match dataset card {declared or 'missing'!r}")
    allowed = allowed_licenses if allowed_licenses is not None else DEFAULT_TRAINING_LICENSES
    if not declared:
        raise DatasetLicenseError(f"{dataset_id} has no declared license; manual review required")
    if declared not in {item.lower() for item in allowed}:
        raise DatasetLicenseError(f"License {declared!r} is not approved for this training run")
    if info.private or info.gated:
        raise DatasetLicenseError(f"{dataset_id} is private or gated; review access terms separately")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('Install dataset support with: pip install -e ".[data]"') from exc
    kwargs = {"split": split, "streaming": streaming, "token": token}
    if config is not None:
        return load_dataset(dataset_id, config, **kwargs)
    return load_dataset(dataset_id, **kwargs)
