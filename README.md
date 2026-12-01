# V71-Multimodal

V71 is an experimental stage-evolving cognition architecture organized around the coupled **Xiang (象) → Shu (数) → Li (理)** update cycle.

This repository is a fresh reference implementation reconstructed from the project architecture decisions. It does not contain the lost earlier training run or its weights.

## Core design

- **Coupled update:** Xiang changes first, then Shu, then Li.
- **Stage evolution (C):** each new evidence event appends a stage; earlier stages are retained.
- **Conflict preservation:** support and refutation evidence can coexist; a changed judgment is not automatically proof of semantic contradiction.
- **Shared multilingual core:** Chinese, English, and Japanese share one evidence and stage ledger.
- **Text first:** a CPU n-gram baseline now supports actual training, generation, evaluation, checkpointing, and resume.
- **Learning adaptation:** per-parameter-group learning-rate control, mastery tracking, spaced review, and prerequisite-based preview planning are provided as framework components.
- **Data sources:** local Termux files and public Hugging Face streaming datasets can be mixed; source/license screening and local manifests are supported.
- **Multimodal boundary:** image/audio/video encoders are not yet validated end-to-end. Text comes first.

## Current implementation status

| Area | Status |
|---|---|
| Stage/evidence model and Xiang→Shu→Li engine | Initial rule-based reference implementation |
| Append-only stage history | Implemented |
| Semantic contradiction and source verification | Basic evidence-weighted claim module; deeper verification still required |
| CPU text training | Trainable n-gram baseline with save/resume |
| Termux local data | TXT, MD, JSONL, CSV input |
| Public dataset streaming | Hugging Face streaming with declared-license screening |
| Mixed data sources | Round-robin local/public text streams |
| Adaptive learning rate | Per optimizer parameter group; intended for gradient-trained models |
| Learning schedule/review | Mastery estimates, spaced review, prerequisite preview |
| Neural multilingual pretraining | Not yet implemented or validated |
| Image/audio/video training | Later phase |
| Comparative cognitive evaluation | Not yet established |

## Quick start

Python 3.10+ is required.

```bash
python -m pip install -e ".[dev]"
pytest
```

Termux setup and phone-local dataset instructions are in [termux/README.md](termux/README.md).

## CPU text baseline

Train from local files:

```bash
python -m v71.cli train-text --data ./corpus --output ./runs/text_model.json --checkpoint-every 50
```

Resume:

```bash
python -m v71.cli train-text --data ./corpus --output ./runs/text_model.json --resume
```

Generate:

```bash
python -m v71.cli generate --model ./runs/text_model.json --prompt "象数理" --tokens 40
```

This n-gram model is a real CPU-trainable baseline useful for validating ingestion, local-domain continuation, dataset mixing, and checkpoint recovery. It is not a Transformer or a pretrained LLM and should not be presented as one. A neural text model is the next major milestone.

## Data governance

A dataset card's license field is only a first screening signal, not proof that all underlying material is cleared for model training. Record source, revision, license, privacy constraints, and dataset hashes. Do not commit private data, credentials, personal records, or model weights to this public repository.

## Evaluation boundary

Training loss alone does not demonstrate cognition or superiority to Transformer baselines. Evaluate stage retention, conflict handling, evidence-triggered revision, counterfactual reasoning, multilingual shared memory, and long-horizon consistency separately.

## License

No license is currently granted. All rights remain with the copyright holder unless a license is added explicitly.
