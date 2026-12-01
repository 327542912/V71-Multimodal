# V71 on Termux (Android CPU-first)

## 1. Prepare Termux

Install Termux from F-Droid or the official GitHub releases. In Termux:

```bash
pkg update && pkg upgrade
pkg install python git
termux-setup-storage
```

Clone the public repository:

```bash
cd ~
git clone https://github.com/327542912/V71-Multimodal.git
cd V71-Multimodal
python -m pip install --upgrade pip
python -m pip install -e .
```

If editable installation is unavailable on your Termux Python build, run commands from the repository root with `PYTHONPATH=.`.

## 2. Train from phone-local files

Put your permitted text datasets under Android Download, for example:

```bash
ls ~/storage/shared/Download
python -m v71.cli train-text \
  --data ~/storage/shared/Download/V71Corpus \
  --output ~/storage/shared/V71/text_model.json \
  --manifest ~/storage/shared/V71/dataset_manifest.json \
  --max-documents 5000 --checkpoint-every 50
```

Supported local formats: `.txt`, `.md`, `.jsonl` (text/content/body field), and `.csv` (text/content/body column). Directories are scanned recursively. Oversized files are skipped by the default per-file size limit.

## 3. Resume training

Use the same output file and add `--resume`:

```bash
python -m v71.cli train-text --data ~/storage/shared/Download/V71Corpus \
  --output ~/storage/shared/V71/text_model.json --resume \
  --max-documents 5000 --checkpoint-every 50
```

The model is saved atomically as JSON. Keep checkpoints on phone storage, not only in a temporary Termux session.

## 4. Generate a continuation

```bash
python -m v71.cli generate --model ~/storage/shared/V71/text_model.json \
  --prompt "象数理一体化模型" --tokens 60
```

## 5. Public datasets and mixed training

The CLI can stream public Hugging Face datasets after installing optional dependencies:

```bash
python -m pip install datasets huggingface_hub
```

A public dataset must have a declared license accepted by the current allowlist. Example:

```bash
python -m v71.cli train-text \
  --data ~/storage/shared/Download/MyNotes \
  --hf-dataset DATASET_ID --license cc-by-4.0 \
  --output ~/storage/shared/V71/mixed_model.json \
  --max-documents 10000
```

Replace DATASET_ID with a real dataset ID after checking its dataset card, source terms, privacy constraints, and underlying content rights. A metadata license field is only a first screening gate, not a legal determination. Never upload private data, access tokens, or personal records to this public repository.

## Current model boundary

The current CPU trainer is an actual trainable n-gram text baseline with persistent counts and resume support. It is useful for validating the end-to-end data/training/checkpoint path and simple local-domain continuation. It is **not** a neural Transformer, pretrained LLM, or evidence of general reasoning. The adaptive per-layer learning-rate controller is provided for subsequent gradient-trained neural modules; count-based n-gram updates do not have a gradient learning rate.

For a neural multilingual text model, use a supported Linux/Python environment (for example proot-distro Ubuntu where compatible PyTorch wheels are available) or a GPU host. Android/Termux native PyTorch availability depends on device, ABI, Python version, and wheel support; do not assume `pip install torch` will work on every phone.
