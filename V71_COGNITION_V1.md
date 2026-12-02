# V71 Cognition V1 (Termux)

The local GGUF model is a replaceable structured-perception component. V71 owns the append-only Xiang -> Shu -> Li state transition and persistent stage ledger. New evidence creates a new stage; earlier stages and counterevidence are retained.

This is an interpretable software architecture, not a trained neural network and not proof of cognition beyond Transformer. Semantic contradiction detection is still limited; the current engine retains evidence and changed stages but does not claim human-level truth evaluation.

## One-command Termux install

```bash
pkg install git python curl -y
curl -fsSL https://raw.githubusercontent.com/327542912/V71-Multimodal/v71-cognition-oneclick/scripts/upgrade_termux.sh -o ~/v71-upgrade.sh
bash ~/v71-upgrade.sh
```

Start llama-server separately on localhost port 8080, then run:

```bash
v71-evolve "第一次观察：记录对象当前状态" object-001
v71-evolve "新增证据：对象状态发生变化" object-001
```

The same object ID appends to the same persistent history. The client requests `chat_template_kwargs.enable_thinking=false` and consumes only `message.content`; it intentionally never exposes `reasoning_content`. If a model template ignores this option, fix server reasoning/template settings.

The installer does not download weights or train the GGUF model. Structured perception quality depends on the local model; robust contradiction detection, multimodal encoders and trainable V71 neural parameters remain future work.
