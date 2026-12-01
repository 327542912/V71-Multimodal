# V71-Multimodal

V71 is an experimental stage-evolving cognition architecture organized around the coupled **Xiang (象) → Shu (数) → Li (理)** update cycle.

This repository is a fresh reference implementation reconstructed from the project architecture decisions. It does not contain the lost earlier training run or its weights.

## Core design

- **Coupled update:** Xiang changes first, then Shu, then Li.
- **Stage evolution (C):** each new evidence event appends a stage; earlier stages are retained.
- **Conflict preservation:** support and refutation evidence can coexist; a changed judgment is not automatically proof of semantic contradiction.
- **Shared multilingual core:** Chinese, English, and Japanese share one evidence and stage ledger.
- **Real neural text inference:** a local GGUF instruction model can be run through llama.cpp. Stage memory, evidence assessment, and review planning are separate modules; automatic RAG-to-chat orchestration remains future work.
- **CPU-first Android:** Termux device detection selects conservative CPU settings. Vulkan/OpenCL are optional and are not assumed to work without a compatible llama.cpp build and device driver.
- **Data sources:** local Termux files and public Hugging Face streaming datasets can be mixed; source/license screening and local manifests are supported.

## Current implementation status

| Area | Status |
|---|---|
| Stage/evidence model and Xiang→Shu→Li engine | Initial rule-based reference implementation |
| Append-only stage history | Implemented |
| Semantic contradiction and source verification | Basic evidence-weighted claim module; deeper verification still required |
| Real pretrained LLM inference | llama.cpp GGUF CLI adapter; not yet tested on the Redmi K70E |
| On-device neural pretraining | Not feasible as the target on this phone |
| CPU text training | Experimental n-gram baseline only; not the main LLM |
| Termux local data | TXT, MD, JSONL, CSV input |
| Public dataset streaming | Hugging Face streaming with declared-license screening |
| Mixed data sources | Round-robin local/public text streams |
| Adaptive learning rate | Per optimizer parameter group; intended for future gradient-trained adapters |
| Learning schedule/review | Mastery estimates, spaced review, prerequisite preview; not yet connected to a live tutor loop |
| Neural LoRA fine-tuning on phone | Not implemented or validated |
| Image/audio/video training | Later phase |
| Comparative cognitive evaluation | Not yet established |

## Run the real LLM

See [termux/README.md](termux/README.md) for the Redmi K70E setup: build llama.cpp, download an instruction-tuned GGUF model, and run:

```bash
python -m v71.cli device
python -m v71.cli chat --model ~/models/v71/model.gguf --prompt "你好，请介绍 V71。"
```

The example model in the guide is Qwen2.5-3B-Instruct GGUF Q4_K_M. Check its current model-specific license before use. The 3B model is a pretrained neural LLM; it is not trained from scratch by this repository.

## Experimental CPU data baseline

```bash
python -m v71.cli train-text --data ./corpus --output ./runs/text_model.json --checkpoint-every 50
python -m v71.cli generate-baseline --model ./runs/text_model.json --prompt "象数理"
```

This n-gram baseline validates ingestion, mixed datasets, and checkpoint recovery only. It is not a Transformer or LLM and must not be presented as one.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Data governance

A dataset card's license field is only a first screening signal, not proof that all underlying material is cleared for model training. Record source, revision, license, privacy constraints, and dataset hashes. Do not commit private data, credentials, personal records, or model weights to this public repository.

## Evaluation boundary

Training loss alone does not demonstrate cognition or superiority to Transformer baselines. Evaluate stage retention, conflict handling, evidence-triggered revision, counterfactual reasoning, multilingual shared memory, and long-horizon consistency separately.

## License

No license is currently granted. All rights remain with the copyright holder unless a license is added explicitly.
