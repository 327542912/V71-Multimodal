# V71-Multimodal

V71 is an experimental, stage-evolving cognition architecture organized around the coupled **Xiang (象) → Shu (数) → Li (理)** update cycle.

This repository is a **fresh reference implementation reconstructed from the project architecture decisions**. It is not a recovery of the previous training run, original source tree, or model weights.

## Core design

- **Coupled update:** a change in Xiang (representation/observed form) drives numerical-state updates, which in turn drive Li (reasoning/judgment) updates.
- **Stage evolution (C):** each new evidence event appends a new stage. Earlier stages remain available rather than being overwritten.
- **Conflict preservation:** changed judgments are retained as explicit historical branches. The current heuristic detects a changed judgment, not semantic contradiction; stronger contradiction detection remains future work.
- **Shared multilingual core:** language is metadata on evidence; Chinese, English, and Japanese inputs share the same underlying stage ledger.
- **Multimodal boundary:** text is the initial implemented input path. Image, audio, and video modules are protocol-level extension points only; no modality encoders are claimed to be implemented.

## Repository status

| Area | Status |
|---|---|
| Stage/evidence data model | Initial reference implementation |
| Xiang → Shu → Li update engine | Initial reference implementation |
| Append-only stage history | Initial reference implementation |
| Historical branch retention | Basic change-history heuristic |
| Text input adapter | Basic implementation |
| Chinese / English / Japanese | Shared storage path; not a claim of language-model-level proficiency |
| Image / audio / video encoders | Not implemented; extension placeholders only |
| Training pipeline / learned model | Not included in this initial reconstruction |
| Checkpoint and resume | Atomic JSON utility only; full training resume is future work |
| Comparative cognitive evaluation | Not yet established |

## Quick start

Requires Python 3.10+.

```bash
python -m pip install -e ".[dev]"
pytest
```

Minimal example:

```python
from v71.core.engine import V71Engine
from v71.core.state import Evidence

engine = V71Engine()
stage = engine.ingest(
    object_id="demo-object",
    evidence=Evidence(content="A new observation", language="en", source="example"),
)
print(stage.stage_index, stage.li.judgment)
```

## Principles and evaluation boundaries

V71 is a research prototype, not a validated general intelligence system. Training loss alone does not demonstrate cognition, reasoning superiority, or performance beyond Transformer baselines. Meaningful evaluation should separately test stage retention, conflict handling, evidence-triggered revision, counterfactual reasoning, multilingual shared memory, and long-horizon consistency against clearly specified baselines.

## Safety and data

Do not commit private datasets, credentials, access tokens, personal records, or model checkpoints. Large generated artifacts should be stored separately with checksums and documented provenance.

## License

No license is currently granted. All rights remain with the copyright holder unless a license is added explicitly.
