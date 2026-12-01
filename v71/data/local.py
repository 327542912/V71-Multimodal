"""Streaming local text datasets for Termux and desktop Python."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
from typing import Iterable, Iterator

TEXT_SUFFIXES = {".txt", ".md", ".jsonl", ".csv"}

def iter_text_files(paths: Iterable[str | Path], *, encoding: str = "utf-8",
                    max_file_bytes: int = 50_000_000) -> Iterator[tuple[str, str]]:
    """Yield (source_path, text) without loading an entire directory into memory."""
    for raw in paths:
        path = Path(raw).expanduser()
        candidates = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES) if path.is_dir() else [path]
        for file in candidates:
            if not file.is_file() or file.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if file.stat().st_size > max_file_bytes:
                continue
            try:
                if file.suffix.lower() == ".jsonl":
                    with file.open("r", encoding=encoding, errors="replace") as handle:
                        for line in handle:
                            try:
                                row = json.loads(line)
                                text = row.get("text") or row.get("content") or row.get("body")
                                if isinstance(text, str) and text.strip():
                                    yield str(file), text
                            except (json.JSONDecodeError, AttributeError):
                                continue
                elif file.suffix.lower() == ".csv":
                    with file.open("r", encoding=encoding, errors="replace", newline="") as handle:
                        reader = csv.DictReader(handle)
                        for row in reader:
                            text = next((row[k] for k in ("text", "content", "body") if row.get(k)), "")
                            if text.strip():
                                yield str(file), text
                else:
                    with file.open("r", encoding=encoding, errors="replace") as handle:
                        for chunk in iter(lambda: handle.read(65536), ""):
                            if chunk.strip():
                                yield str(file), chunk
            except (OSError, UnicodeError):
                continue

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_dataset_manifest(paths: Iterable[str | Path], output: str | Path,
                           declared_license: str = "user_supplied_review_required") -> dict:
    entries = []
    for raw in paths:
        p = Path(raw).expanduser()
        files = [x for x in p.rglob("*") if x.is_file()] if p.is_dir() else [p]
        for f in files:
            if f.suffix.lower() in TEXT_SUFFIXES and f.exists():
                entries.append({"path": str(f), "bytes": f.stat().st_size,
                                "sha256": file_sha256(f), "license": declared_license})
    manifest = {"schema_version": 1, "datasets": entries}
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
