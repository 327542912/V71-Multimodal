# V71 Cognition Integrated (Termux)

This release integrates a local OpenAI-compatible GGUF model as the structured-perception backend and keeps the Xiang -> Shu -> Li stage-evolution engine, evidence history and ledger under V71 control.

## What it does

- Each new observation creates an append-only stage; it never replaces prior stages.
- The model receives a compact prior-stage context so it can identify potential conflicts against earlier hypotheses.
- Observations, hypotheses, counterevidence, uncertainties and numeric measurements are stored separately.
- Numeric measurements are retained as evidence-linked time series instead of silently overwriting earlier values.
- Explicit model-reported counterevidence or potential contradictions create a retained parallel branch containing the previous stage and the alternative stage.
- The JSON ledger is atomically replaced and restored on the next process start.
- Supports Chinese, English and Japanese language tags in a shared object history.
- CLI accepts both `v71-evolve "text" object-id` and the explicit `--text/--object` form.

## Install / upgrade on Termux

```bash
curl -fsSL https://raw.githubusercontent.com/327542912/V71-Multimodal/v71-final-integrated/scripts/upgrade_termux.sh -o ~/v71-upgrade.sh
bash ~/v71-upgrade.sh
```

Start llama-server in another Termux session on localhost port 8080. Then:

```bash
v71-evolve "第一次观察：记录对象当前状态" object-001
v71-evolve "新增证据：对象状态发生变化" object-001
```

Inspect the ledger:

```bash
python -m json.tool ~/V71-Multimodal/v71_runs/cognition_memory.json
```

## Important boundaries

This is a runnable, interpretable cognition architecture prototype, not a newly trained foundation model. The local LLM generates structured perceptions; V71 owns evidence aggregation, state transitions, branch retention and persistence. Conflict branches are based on the model's explicit conflict assessment and must be treated as potential conflicts, not proof of objective contradiction. Independent semantic verification, trainable V71 neural parameters, true online weight learning, and production multimodal fusion still require dedicated training and evaluation. No claim of superiority over Transformer is made.
